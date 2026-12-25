"""Exact QA prompt assembly and versioned contract-cost adapter.

No model weights loaded. Rates are supplied, never inferred from old gamma/160.
"""
from dataclasses import dataclass
from decimal import Decimal
import hashlib
import json
from .runtime import amount, ContractError, Phase

VERSION = 'budget-pair-v1'
SYSTEM = ('Answer the question using your knowledge and any supplied evidence. '
          'Give your best short answer even if uncertain. Reply only with the shortest '
          'answer span, or yes/no. Do not explain or restate the question.')


def messages(question, sentences):
    user = 'Question: ' + question
    if sentences:
        user += '\nEvidence:\n' + '\n'.join('- ' + s for s in sentences)
    return [{'role':'system','content':SYSTEM},
            {'role':'user','content':user+'\nShort answer:'}]


@dataclass(frozen=True)
class Prompt:
    text: str
    input_ids: tuple
    baseline_tokens: int
    evidence_tokens: int
    sentence_ids: tuple
    sha256: str


class PromptAssembler:
    def __init__(self, tokenizer, context_window, max_new_tokens, max_input_tokens=None, family='qwen25'):
        if not getattr(tokenizer, 'chat_template', None):
            raise ValueError('chat template required; no silent fallback')
        if context_window <= 0 or max_new_tokens <= 0 or max_new_tokens >= context_window:
            raise ValueError('invalid context/output limits')
        if max_input_tokens is not None and max_input_tokens <= 0:
            raise ValueError('invalid input limit')
        self.tokenizer = tokenizer
        self.window = context_window
        self.output = max_new_tokens
        self.input_limit = max_input_tokens or context_window
        self.family = family

    def encode_messages(self, msgs):
        if self.family == 'qwen35':
            from .model_adapter import render_prompt
            text = render_prompt(self.tokenizer, msgs, 'qwen35')
            ids = tuple(self.tokenizer(text, add_special_tokens=False)['input_ids'])
            return text, ids
        text = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tuple(self.tokenizer(text, add_special_tokens=False)['input_ids'])
        return text, ids

    def build(self, question, ids, store):
        ids = tuple(ids)
        if len(set(ids)) != len(ids) or any(i not in store for i in ids):
            raise ContractError('duplicate or unknown source IDs')
        text, tokens = self.encode_messages(messages(question,[store[i].text for i in ids]))
        _, baseline = self.encode_messages(messages(question,[]))
        delta = len(tokens)-len(baseline)
        if delta < 0:
            raise ContractError('negative prompt delta; fee convention must be resolved')
        if len(tokens)>self.input_limit or len(tokens)+self.output>self.window:
            raise ContractError('prompt exceeds input/output window; no truncation')
        return Prompt(text,tokens,len(baseline),delta,ids,
                      hashlib.sha256(text.encode()).hexdigest())

    def measure_joint(self, msgs, output_cap):
        """Measure actual supplied analysis template, without inventing its schema."""
        text, ids = self.encode_messages(msgs)
        if output_cap <= 0 or len(ids)>self.input_limit or len(ids)+output_cap>self.window:
            raise ContractError('joint input/output window exceeded')
        return dict(input_tokens=len(ids), output_cap=output_cap,
                    prompt_sha256=hashlib.sha256(text.encode()).hexdigest())


class CostAPI:
    """Declared linear tariff, not a measured-FLOPs/latency hard bound.

    config: unit, calibration_id, reference, rates.
    rates[action]: fixed, input, output (all in reference-token-equivalent units).
    startup and joint required. Negative/absent/nonfinite rates rejected.
    """
    def __init__(self, config):
        if config.get('status') in ('withdrawn', 'paused'):
            raise ValueError('cost configuration withdrawn/paused; query-specific startup calibration required')
        if config.get('unit') != 'generator_input_token_equivalent':
            raise ValueError('unsupported/mixed unit')
        if not config.get('calibration_id') or not config.get('reference'):
            raise ValueError('calibration provenance required')
        self.startup_spec = config.get('startup_length')
        if self.startup_spec:
            if self.startup_spec.get('validation_status') != 'passed' or not self.startup_spec.get('validation_sha256'):
                raise ValueError('startup validation required')
            self.startup_coefficients = tuple(amount(x) for x in self.startup_spec['coefficients'])
            if len(self.startup_coefficients)!=3: raise ValueError('startup coefficients')
        self.length_cost = None
        if config.get('model') == 'declared_length_tariff_v1':
            if config.get('validation_status') != 'passed' or not config.get('validation_sha256'):
                raise ValueError('independent validation provenance required')
            from .length_cost import LengthCost
            self.length_cost = LengthCost(config['joint_length'])
        elif config.get('model') != 'declared_linear_tariff':
            raise ValueError('must explicitly declare linear tariff')
        # Cross-encoder selector tariff (106号). Priced per (question, sentence)
        # pair with no decode term, so it cannot reuse LengthCost.
        self.rerank_cost = None
        if config.get('rerank_length'):
            from .rerank_cost import RerankCost
            self.rerank_cost = RerankCost(config['rerank_length'])
        self.hash = hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
        self.rates = {}
        for action in (('startup',) if self.length_cost else ('startup','joint')):
            row = config['rates'][action]
            self.rates[action] = tuple(amount(row[k]) for k in ('fixed','input','output'))
        self.unit=config['unit']
        self.pending_quotes={}

    def charge(self, action, input_tokens=0, output_tokens=0):
        if not isinstance(input_tokens,int) or not isinstance(output_tokens,int) or min(input_tokens,output_tokens)<0:
            raise ValueError('invalid usage')
        if action == 'startup' and self.startup_spec:
            spec=self.startup_spec
            if output_tokens!=0 or not spec['min_input_tokens']<=input_tokens<=spec['max_input_tokens']:
                raise ValueError('startup length outside validated range')
            a,b,c=self.startup_coefficients
            n=input_tokens
            return (a+b*n+c*n*n+amount(2*spec['documents']*spec['dimension']))/amount(spec['reference_flops'])
        if action == 'joint' and self.length_cost:
            return self.length_cost.charge(input_tokens,output_tokens)
        fixed,inp,out=self.rates[action]
        return fixed+inp*input_tokens+out*output_tokens

    def quote(self, action, input_tokens=0, output_cap=0):
        return dict(action=action,upper_bound=str(self.charge(action,input_tokens,output_cap)),
                    input_tokens=input_tokens,output_cap=output_cap,
                    config_sha256=self.hash,unit=self.unit)

    def reserve(self, ledger, action_id, quote):
        expected=self.quote(quote['action'],quote['input_tokens'],quote['output_cap'])
        if quote!=expected:
            raise ContractError('quote/config mismatch')
        ledger.reserve(action_id,quote['upper_bound'])
        self.pending_quotes[(ledger,action_id)]=dict(quote)

    def settle(self, ledger, action_id, action, input_tokens, output_tokens):
        # Real failure partial usage requires an explicit provider receipt; do not guess zero.
        key=(ledger,action_id)
        if key not in self.pending_quotes:
            raise ContractError('missing quote for receipt')
        quote=self.pending_quotes[key]
        if action != quote['action'] or input_tokens != quote['input_tokens']:
            raise ContractError('receipt action/input differs from quoted operation')
        actual=self.charge(action,input_tokens,output_tokens)
        ledger.settle(action_id,actual)
        del self.pending_quotes[key]

    # ---- select: per-pair cross-encoder tariff (106号) -------------------
    # The generic quote/settle carry a scalar input_tokens, but F(n) is
    # non-linear per pair, so the batch total is not F(sum n). These parallel
    # methods carry the frozen per-pair length tuple instead. The tariff is
    # deterministic (no decode sampling), so quote == actual by construction
    # and BudgetLedger.settle can never see actual > upper.

    def charge_select(self, pair_lengths):
        if not self.rerank_cost:
            raise ContractError('select action requires a rerank_length tariff')
        return self.rerank_cost.charge(pair_lengths)

    def quote_select(self, pair_lengths):
        lengths = tuple(int(n) for n in pair_lengths)
        return dict(action='select', upper_bound=str(self.charge_select(lengths)),
                    pair_lengths=lengths, n_pairs=len(lengths),
                    config_sha256=self.hash, unit=self.unit)

    def reserve_select(self, ledger, action_id, quote):
        expected = self.quote_select(quote['pair_lengths'])
        if quote != expected:
            raise ContractError('select quote/config mismatch')
        ledger.reserve(action_id, quote['upper_bound'])
        self.pending_quotes[(ledger, action_id)] = dict(quote)

    def settle_select(self, ledger, action_id, pair_lengths):
        key = (ledger, action_id)
        if key not in self.pending_quotes:
            raise ContractError('missing quote for receipt')
        quote = self.pending_quotes[key]
        lengths = tuple(int(n) for n in pair_lengths)
        if quote['action'] != 'select' or quote['pair_lengths'] != lengths:
            raise ContractError('receipt pair lengths differ from quoted operation')
        ledger.settle(action_id, self.charge_select(lengths))
        del self.pending_quotes[key]


def finalize_exact(guard, ledger, assembler, generate):
    """Use real prompt IDs in guard/ledger path; callback must consume these IDs.

    No QA scoring/filtering. Backend exceptions propagate; invocation stays closed.
    Final input tariff is charged on submission, including failed QA submission.
    This explicit convention must match production billing before real experiments.
    """
    guard.require(Phase.FINAL)
    chosen=None
    for ids in reversed(guard.candidates):
        try:
            prompt=assembler.build(guard.question,ids,guard._store)
        except ContractError:
            continue
        if prompt.evidence_tokens <= ledger.available:
            chosen=prompt
            break
    if chosen is None:
        raise ContractError('even base prompt infeasible; cannot claim valid QA execution')
    action=guard.qid+':final_input'
    ledger.reserve(action,chosen.evidence_tokens)
    # Charge frozen prompt once before dispatch; never reconstruct/re-tokenize downstream.
    ledger.settle(action,chosen.evidence_tokens)
    answer=guard.generate_once(generate,chosen)
    return chosen,answer
