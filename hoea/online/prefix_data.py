"""Offline data partitioning and immutable stage manifests for 143/144."""
from __future__ import annotations
from collections import defaultdict
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import random
import time
from .prefix_menu import fingerprint, PrefixPaidView, PrefixTariff

ROOT = Path(__file__).resolve().parents[2]
GROUP_DEFINITION = 'gold_support_sentence_component_v1'
EXPERIMENT_SCOPE = 'fixed_corpus_new_query_generalization'
GROUP_BOOTSTRAP_UNIT = 'support_sentence_group'


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def read_rows(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def write_json(path, obj):
    p=Path(path); tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    tmp.replace(p)


def write_rows(path, rows):
    with Path(path).open('w') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=False)+'\n'); f.flush()


def source_hashes():
    paths = [*sorted((ROOT/'hoea/online').glob('prefix_*.py')),
             *sorted((ROOT/'scripts').glob('*prefix*.py')),
             ROOT/'hoea/online/accounting.py', ROOT/'hoea/online/runtime.py',
             ROOT/'hoea/online/context_sentence_selector.py', ROOT/'hoea/online/model_adapter.py',
             ROOT/'hoea/online/conditional_gain_head.py',ROOT/'hoea/online/conditional_gain_policy.py',
             ROOT/'scripts/extract_conditional_gain_features.py',
             ROOT/'scripts/export_musique.py', ROOT/'scripts/export_squad.py',
             ROOT/'hoea/real/backends.py',
             ROOT/'hoea/real/measure.py', ROOT/'hoea/real/metrics.py',
             ROOT/'docs/143-all-prefix-gain-head-design.md',
             ROOT/'docs/144-all-prefix-experiment-protocol.md',
             ROOT/'docs/148-fixed-corpus-split-proposal.md']
    return {str(p.relative_to(ROOT)):digest(p) for p in paths}


@contextmanager
def stage(out, name, inputs=None, synthetic=False):
    out=Path(out); out.mkdir(parents=True, exist_ok=False)
    inputs={str(Path(p).resolve()):digest(p) for p in (inputs or [])}
    started=time.perf_counter()
    write_json(out/'status.json',dict(status='running',stage=name,synthetic=synthetic))
    try:
        yield out
        files={str(p.relative_to(out)):digest(p) for p in sorted(out.rglob('*'))
               if p.is_file() and p.name not in ('status.json','summary.json')}
        summary=dict(status='complete',stage=name,synthetic=synthetic, inputs_sha256=inputs,
                     files_sha256=files, source_sha256=source_hashes(),
                     elapsed_seconds_including_io=time.perf_counter()-started)
        write_json(out/'summary.json',summary); write_json(out/'status.json',summary)
    except BaseException as exc:
        write_json(out/'status.json',dict(status='incomplete',stage=name,error=repr(exc),synthetic=synthetic))
        raise


def verify_stage(path, stage_name=None, check_sources=True):
    path=Path(path); summary=read_json(path/'summary.json')
    status=read_json(path/'status.json')
    if summary != status or summary['status'] != 'complete' or (stage_name and summary['stage'] != stage_name):
        raise ValueError('stage incomplete/wrong kind')
    for rel,h in summary['files_sha256'].items():
        if digest(path/rel)!=h:
            raise ValueError('stage output hash mismatch: '+rel)
    unavailable=[]
    for p,h in summary['inputs_sha256'].items():
        if Path(p).exists() and digest(p)!=h:
            raise ValueError('stage input changed: '+p)
        if not Path(p).exists():unavailable.append(p)
    if check_sources and summary['source_sha256'] != source_hashes():
        raise ValueError('source/protocol changed since stage; do not mix experiment versions')
    return dict(summary,unavailable_input_paths=unavailable)


def norm(text):
    return ' '.join(str(text).casefold().split())


def record_sources(record):
    keys=set()
    for c in record['chunks']:
        if c['rank']>10:
            continue
        text=norm(' '.join(s['text'] for s in c['sentences']))
        if text:
            keys.add('text:'+fingerprint(text))
        if c.get('doc_id'):
            keys.add('doc:'+str(c['doc_id']))
    return keys


def support_texts(r):
    result=set()
    for key in ('gold_sentences','supporting_sentences','gold_support_sentences'):
        for s in r.get(key, []):
            result.add(norm(s['text'] if isinstance(s,dict) else s))
    for nugget in r.get('nuggets',[]):
        if nugget.get('source')=='supporting_fact' and nugget.get('text'):
            result.add(norm(nugget['text']))
    # Offline exclusion/grouping only, never used by selection features.
    for c in r.get('chunks',[]):
        for s in c.get('sentences',[]):
            if s.get('is_support') or s.get('gold') or s.get('mask',0):
                result.add(norm(s['text']))
    return {s for s in result if s}


def split_keys(record):
    """Offline only. Never attach these gold-derived keys to public records."""
    supports = support_texts(record)
    if not supports:
        raise ValueError('annotated support sentences required for split: ' + str(record.get('qid')))
    return {'query:' + fingerprint(norm(record['question']))} | {
        'support:' + fingerprint(text) for text in supports}


def support_components(rows):
    parents = list(range(len(rows)))
    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]; i = parents[i]
        return i
    seen = {}
    for i, row in enumerate(rows):
        for key in split_keys(row):
            if key in seen: parents[find(i)] = find(seen[key])
            else: seen[key] = i
    groups = defaultdict(list)
    for i in range(len(rows)): groups[find(i)].append(i)
    return list(groups.values())


def overlap_report(splits):
    """Expose allowed candidate reuse and require question/support isolation."""
    result = []
    names = list(splits)
    for ai, a in enumerate(names):
        for b in names[ai + 1:]:
            for da in ('musique', 'squad'):
                for db in ('musique', 'squad'):
                    left = [r for r in splits[a] if r['dataset'] == da]
                    right = [r for r in splits[b] if r['dataset'] == db]
                    ka = set().union(*(split_keys(r) for r in left)) if left else set()
                    kb = set().union(*(split_keys(r) for r in right)) if right else set()
                    overlap = ka & kb
                    if overlap: raise ValueError('query/support split leakage')
                    # Canonical text hashes, so alternate IDs cannot hide reuse.
                    sources = lambda rows: {k for r in rows for k in record_sources(r) if k.startswith('text:')}
                    sa, sb = sources(left), sources(right)
                    shared = sa & sb
                    result.append(dict(split_a=a, split_b=b, dataset_a=da, dataset_b=db,
                        query_overlap=0, annotated_support_overlap=0,
                        candidate_paragraphs_a=len(sa), candidate_paragraphs_b=len(sb),
                        shared_candidate_paragraphs=len(shared),
                        fraction_of_a=len(shared)/len(sa) if sa else None,
                        fraction_of_b=len(shared)/len(sb) if sb else None,
                        jaccard=len(shared)/len(sa | sb) if sa | sb else None))
    return dict(group_definition=GROUP_DEFINITION, experiment_scope=EXPERIMENT_SCOPE,
        pairs=result, note='Candidate reuse allowed; support annotation isolation is not unseen-document/fact isolation.')


def candidate_input_receipt(records, source_manifest):
    """Reuse only verified offline RRF outputs; never relax model-stage checks."""
    directory = Path(records).parent
    summary = verify_stage(directory, 'source_candidates', check_sources=False)
    if summary['synthetic']: raise ValueError('synthetic candidate stage forbidden')
    for path, expected_name in ((records, 'candidate_records.jsonl'), (source_manifest, 'source_manifest.json')):
        if Path(path).resolve() != (directory/expected_name).resolve():
            raise ValueError('candidate/source receipt does not bind configured file')
        if digest(path) != summary['files_sha256'].get(expected_name):
            raise ValueError('candidate/source receipt hash mismatch')
    # A split-rule revision does not change raw export or RRF construction.
    unchanged = ('hoea/online/prefix_sources.py', 'scripts/prepare_prefix_sources.py',
                 'scripts/export_musique.py', 'scripts/export_squad.py', 'hoea/real/backends.py')
    for rel in unchanged:
        if summary['source_sha256'].get(rel) != digest(ROOT/rel):
            raise ValueError('candidate construction changed; explicit migration required: ' + rel)
    return dict(stage_summary_sha256=digest(directory/'summary.json'),
        stage_source_sha256=summary['source_sha256'], unchanged_construction_files=list(unchanged),
        reuse_scope='immutable offline candidates only; no legacy features, QA, models or gates reused')


def canonical_record(r):
    if not isinstance(r.get('question'),str) or not r['question'].strip() or not r.get('qid'):
        raise ValueError('missing query identity/text')
    chunks=[]
    for c in r['chunks']:
        if c['rank']>10:
            continue
        text=' '.join(s['text'] for s in c['sentences'])
        doc=str(c.get('doc_id') or fingerprint(norm(text)))
        chunks.append(dict(rank=int(c['rank']),doc_id=doc,
            sentences=[dict(sid=str(s['sid']),text=str(s['text'])) for s in c['sentences']]))
    ranks=[c['rank'] for c in chunks]
    if ranks != sorted(set(ranks)) or any(k<1 for k in ranks):
        raise ValueError('candidate order changed/invalid')
    sids=[s['sid'] for c in chunks for s in c['sentences']]
    if len(sids)!=len(set(sids)):
        raise ValueError('duplicate candidate IDs')
    return dict(qid=str(r['qid']),question=r['question'],chunks=chunks)


def grouped_folds(rows, n_folds, seed=143):
    groups=defaultdict(list)
    for i,r in enumerate(rows): groups[r['group']].append(i)
    if len(groups)<n_folds:
        raise ValueError('not enough support-sentence groups for requested folds')
    order=sorted(groups, key=lambda g:(-len(groups[g]), fingerprint([seed,g])))
    folds=[[] for _ in range(n_folds)]
    for g in order:
        j=min(range(n_folds),key=lambda j:(len(folds[j]),j)); folds[j].extend(groups[g])
    return [sorted(f) for f in folds]


class AllocationFailure(ValueError):
    def __init__(self, details):
        self.details = details
        super().__init__(json.dumps(details))


def allocate_components(components, targets, seed=143):
    """Whole-group allocation with simultaneous size and dataset constraints.

    Aggregate only by (MuSiQue count, SQuAD count), then assign actual groups
    by a fixed hash order. The integer problem has three variables per *type*,
    not per query; no text, QA outcome or model score is optimized.
    """
    import numpy as np
    import scipy
    from scipy.optimize import milp, Bounds, LinearConstraint
    if len(targets) != 3 or any(not isinstance(t,int) or t<=0 for t in targets):
        raise ValueError('three positive integer split targets required')
    types=defaultdict(list)
    for group in components:
        if not group: raise ValueError('empty support component')
        ds=[r['dataset'] for r in group]
        if any(d not in ('musique','squad') for d in ds):raise ValueError('unknown target dataset')
        types[(ds.count('musique'),ds.count('squad'))].append(group)
    keys=sorted(types,key=lambda key:(-sum(key),fingerprint([seed,key])))
    if not keys:raise AllocationFailure(dict(reason='no eligible groups',solver_status='not_run'))
    ng=len(keys);nvar=3*ng+6
    upper=np.array([v for key in keys for v in [len(types[key])]*3]+[4*max(targets)]*6,dtype=float)
    matrix=[];lower=[];higher=[]
    def constrain(coeff,lo,hi):
        matrix.append(coeff);lower.append(lo);higher.append(hi)
    for gi,key in enumerate(keys):
        a=np.zeros(nvar);a[3*gi:3*gi+3]=1
        constrain(a,0,len(types[key]))
    for j,target in enumerate(targets):
        m=np.zeros(nvar);s=np.zeros(nvar)
        for gi,key in enumerate(keys):m[3*gi+j]=key[0];s[3*gi+j]=key[1]
        total=m+s
        constrain(total,(9*target+9)//10,(11*target)//10)
        constrain(20*m-9*total,0,np.inf)
        constrain(20*m-11*total,-np.inf,0)
        for di,count in enumerate((m,s)):
            deviation=np.zeros(nvar);deviation[3*ng+2*j+di]=-1
            constrain(2*count+deviation,-np.inf,target)
            constrain(-2*count+deviation,-np.inf,-target)
    a=np.asarray(matrix);lo=np.asarray(lower);hi=np.asarray(higher)
    objective=np.zeros(nvar);objective[3*ng:]=1
    options=dict(presolve=True,mip_rel_gap=0.)
    first=milp(objective,integrality=np.ones(nvar),bounds=Bounds(np.zeros(nvar),upper),
               constraints=LinearConstraint(a,lo,hi),options=options)
    if not first.success:
        raise AllocationFailure(dict(reason='integer quota constraints infeasible' if first.status==2 else 'quota solver did not finish optimally',
            solver_status=int(first.status),solver_message=str(first.message),scipy_version=scipy.__version__,
            group_types=ng,targets=list(targets)))
    optimum=int(round(first.fun))
    # Preserve the best size/balance deviation exactly; seed143 only breaks ties.
    tie=np.zeros(nvar)
    for gi,key in enumerate(keys):
        for j in range(3):tie[3*gi+j]=1+int(fingerprint([seed,'allocation',key,j])[:12],16)/(16**12)
    second=milp(tie,integrality=np.ones(nvar),bounds=Bounds(np.zeros(nvar),upper),
        constraints=LinearConstraint(np.vstack([a,objective]),np.append(lo,optimum),np.append(hi,optimum)),options=options)
    if not second.success:
        raise AllocationFailure(dict(reason='quota tie-break solver did not finish optimally',solver_status=int(second.status),solver_message=str(second.message)))
    x=np.rint(second.x).astype(int)
    if np.max(np.abs(second.x-x))>1e-6 or np.any(a@x<lo-1e-6) or np.any(a@x>hi+1e-6) or int(objective@x)!=optimum:
        raise AllocationFailure(dict(reason='quota solver integer certificate failed validation'))
    splits=[[],[],[]];unassigned=[];allocation=[]
    for gi,key in enumerate(keys):
        ordered=sorted(types[key],key=lambda g:fingerprint([seed,sorted(r['public']['qid'] for r in g)]))
        start=0;assigned=[]
        for j in range(3):
            number=int(x[3*gi+j]);assigned.append(number)
            for group in ordered[start:start+number]:
                group_id=fingerprint([GROUP_DEFINITION,sorted(r['public']['qid'] for r in group)])
                for r in group:r['group']=group_id
                splits[j].extend(group)
            start+=number
        unassigned.extend(r['public']['qid'] for g in ordered[start:] for r in g)
        allocation.append(dict(musique=key[0],squad=key[1],available_groups=len(ordered),assigned_groups=assigned))
    counts=[{d:sum(r['dataset']==d for r in part) for d in ('musique','squad')} for part in splits]
    for target,part,count in zip(targets,splits,counts):
        n=len(part);m=count['musique']
        if not (9*target<=10*n<=11*target and 9*n<=20*m<=11*n):
            raise AllocationFailure(dict(reason='materialized integer quotas failed validation'))
    return splits,unassigned,counts,dict(algorithm='joint_integer_group_quotas_v1',seed=seed,
        scipy_version=scipy.__version__,numpy_version=np.__version__,solver='scipy.optimize.milp / HiGHS',
        first_status=int(first.status),tie_status=int(second.status),optimal_target_deviation_twice=optimum,
        actual=[len(part) for part in splits],dataset_counts=counts,type_allocations=allocation,
        objective='minimize sum |2*dataset_count-target|, then fixed hash tie-break; no QA/model scores',
        reproducibility='fixed input/code/solver environment; exact assigned qids saved; cross-version identity not assumed')


def prepare(records_path, histories, out, *, targets=(600,200,400), synthetic=False, source_manifest=None, query_check=None):
    if not synthetic and (not histories or source_manifest is None or query_check is None):
        raise ValueError('formal prepare requires historical exclusion records and official-train provenance')
    rows=read_rows(records_path)
    if len({r['qid'] for r in rows})!=len(rows):
        raise ValueError('duplicate candidate qid')
    provenance=read_json(source_manifest) if source_manifest else {}
    candidate_receipt = candidate_input_receipt(records_path, source_manifest) if not synthetic else None
    if not synthetic:
        for ds in ('musique','squad'):
            p=provenance[ds]
            if p['official_split']!='train' or digest(p['source_file'])!=p['sha256']:
                raise ValueError('unverified official train provenance')
    old=[r for p in histories for r in read_rows(p)]
    old_ids={str(r['qid']) for r in old}
    old_questions={norm(r['question']) for r in old}
    old_support=set().union(*(support_texts(r) for r in old)) if old else set()
    kept=[]; excluded=[]
    for r in rows:
        reason = 'historical_qid' if str(r['qid']) in old_ids else (
                 'historical_question' if norm(r['question']) in old_questions else (
                 'historical_support' if support_texts(r)&old_support else ''))
        if reason:
            excluded.append(dict(qid=r['qid'],reason=reason));continue
        if r['dataset'] not in ('musique','squad'):
            raise ValueError('target data must be musique/squad answerable')
        if query_check is not None:
            try:query_check(r['question'])
            except ValueError:
                excluded.append(dict(qid=r['qid'],reason='query_only_startup_domain'));continue
        golds=r.get('answers',r.get('gold_answers',r.get('gold_answer')))
        if isinstance(golds,dict):golds=golds.get('text')
        if isinstance(golds,str): golds=[golds]
        if not isinstance(golds,list) or not golds or not all(isinstance(a,str) and a.strip() for a in golds):
            raise ValueError('answerable offline QA references required')
        if not synthetic and r.get('source_dataset_sha256') != provenance[r['dataset']]['sha256']:
            raise ValueError('record lacks export provenance linking original dataset')
        split_keys(r)  # reject missing annotations before any partition is accepted
        kept.append(dict(raw=r,public=canonical_record(r),dataset=r['dataset'],answers=golds))
    components=[[kept[i] for i in group] for group in support_components([r['raw'] for r in kept])]
    # Fixed component order; the joint allocator enforces dataset quotas as well.
    components.sort(key=lambda g:(-len(g),fingerprint([143,sorted(r['public']['qid'] for r in g)])))
    try:
        splits,unassigned,counts,allocation=allocate_components(components,targets)
    except AllocationFailure as exc:
        details=dict(exc.details,group_definition=GROUP_DEFINITION,experiment_scope=EXPERIMENT_SCOPE,
            independent_components=len(components),largest_component=max(map(len,components),default=0),
            target=list(targets),historical_exclusions=len(excluded))
        inputs=[records_path,*histories]+([source_manifest] if source_manifest else [])
        with stage(out,'prepare',inputs,synthetic) as dst:
            write_json(dst/'data_preflight.json',details)
            raise ValueError('data_preflight: '+json.dumps(details)) from exc
    if not synthetic:
        for i,t in enumerate(targets):
            n=len(splits[i]); ratio=counts[i]['musique']/max(1,n)
            if not .9*t<=n<=1.1*t or not .45<=ratio<=.55:
                details=dict(reason='support-sentence group quotas unavailable; revise before QA',
                    group_definition=GROUP_DEFINITION, experiment_scope=EXPERIMENT_SCOPE,
                    independent_components=len(components),largest_component=max(map(len,components),default=0),
                    target=list(targets),actual=[len(s) for s in splits],
                    dataset_counts=[dict(c) for c in counts],historical_exclusions=len(excluded))
                inputs=[records_path,*histories]+([source_manifest] if source_manifest else [])
                with stage(out,'prepare',inputs,synthetic) as dst:
                    write_json(dst/'data_preflight.json',details)
                    raise ValueError('data_preflight: '+json.dumps(details))
    if any(not s for s in splits):
        raise ValueError('data_preflight: empty split')
    inputs=[records_path,*histories]+([source_manifest] if source_manifest else [])
    if candidate_receipt: inputs.append(Path(records_path).parent/'summary.json')
    partition_id=fingerprint(dict(records=digest(records_path),histories=[digest(p) for p in histories],
        group_definition=GROUP_DEFINITION,source_sha256=source_hashes(),
        assigned={name:sorted(r['public']['qid'] for r in sub) for name,sub in zip(('fit','cal','test'),splits)}))
    with stage(out,'prepare',inputs,synthetic) as dst:
        meta=[]; private=[]
        for name, sub in zip(('fit','cal','test'),splits):
            write_rows(dst/(name+'_records.jsonl'),[r['public'] for r in sub])
            write_rows(dst/(name+'_labels.jsonl'),[dict(qid=r['public']['qid'],answers=r['answers']) for r in sub])
            for r in sub:
                meta.append(dict(qid=r['public']['qid'],group=r['group'],dataset=r['dataset'],split=name,
                                 group_definition=GROUP_DEFINITION,partition_id=partition_id))
                private.append(dict(qid=r['public']['qid'],split=name,keys=sorted(split_keys(r['raw']))))
        write_rows(dst/'metadata.jsonl',meta)
        write_json(dst/'allocation.json',allocation)
        write_rows(dst/'offline_partition_keys.jsonl',private)
        write_json(dst/'overlap_audit.json',overlap_report({name:[r['raw'] for r in sub]
            for name,sub in zip(('fit','cal','test'),splits)}))
        write_rows(dst/'exclusions.jsonl',excluded)
        write_json(dst/'manifest.json',dict(synthetic=synthetic,targets=list(targets),
            allocation_algorithm=allocation['algorithm'],dataset_counts=allocation['dataset_counts'],
            group_definition=GROUP_DEFINITION,experiment_scope=EXPERIMENT_SCOPE,partition_id=partition_id,
            support_components=len(components),largest_support_component=max(map(len,components),default=0),
            candidate_input_receipt=candidate_receipt,
            actual={n:len(s) for n,s in zip(('fit','cal','test'),splits)},
            source_provenance=provenance,unassigned_qids=unassigned,records_sha256=digest(records_path)))
    return read_json(Path(out)/'manifest.json')


def math_floor(x):
    return int(x+1e-9)


def load_cases(path):
    cases=[]
    for r in read_rows(path):
        view=PrefixPaidView.from_dict(r['view'])
        f1={int(k):float(v) for k,v in r['f1'].items()}
        expected={c.m for c in view.contexts if c.feasible}
        if set(f1)!=expected or any(not 0<=v<=1 for v in f1.values()):
            raise ValueError('missing/nonfinite exact-set QA labels')
        case=dict(r,view=view,f1=f1,gains={m:f1[m]-f1[0] for m in expected if m})
        cases.append(case)
    if not cases or len({r['qid'] for r in cases})!=len(cases):
        raise ValueError('empty/duplicate case panel')
    return cases
