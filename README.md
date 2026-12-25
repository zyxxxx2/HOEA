# HOEA · Hierarchical Online Evidence Allocation

HOEA allocates a shared enhancement budget across queries arriving in an unknown order with no known horizon. This research release implements the Fixed and Dynamic policies from the frozen E7 experiments at the **cached evidence replay** boundary.

## Quick start

Run from the directory containing this README. Tested with Python 3.9.6 and NumPy 2.0.2 on CPU.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python demo.py
.venv/bin/python -m unittest discover -s tests
```

The demo uses synthetic records and a toy router. Both policies process three queries and then return two direct decisions under a budget of 10. Dynamic first processes depth 1 and expands to 2. The trace reports cumulative spending. These examples demonstrate control flow only.

## Online decision

Create one `hoea.policy.Policy` per stream and call `step(record, gains)` once per arrival. The price clock uses the fraction of the budget already spent. A constant clock is also allowed. Both variants use affordability checks with learned admission disabled.

* **Fixed** processes a calibrated depth from {1, 2, 4, 6, 8, 10}.
* **Dynamic** pays for depth 1, forms a provisional prefix and uses a ridge router to stop or expand once. Only the router lookup balance is clamped to the fitted grid. The ledger retains the true available balance.
* At the final depth the selector considers the empty prefix and available powers of two. It pays for the sparse head and maximizes predicted gain minus the price times incremental evidence cost among affordable prefixes. A direct decision retains all charges already incurred.

### Replay input

See `demo.arrivals` and `tests/test_frozen_c_depth_stream.py` for an executable schema. A cached backend simulates paid reveals. The policy receives no future arrivals.

- `record["paid"][str(k)]` contains startup, processing quote, realized processing, reusable score and projection charges, n, input_dim and contexts. Use consistent token-equivalent units across all fees and the ledger.
- Each context has prefix length m, fee, provisional prediction, source sentence IDs, prompt hash and QA reference. Include m=0 for direct generation.
- `record["probe_features"]["1"][str(m)]` supplies the 272 probe features for Dynamic. The router combines them with state features. Pass a fitted `online.frozen_c_depth_stream.Router` to the policy.
- `gains[k][m]` uses integer keys and contains final sparse-head estimates. The selector reads only the paid depth. Keep answers, QA quality and support labels outside online inputs.

A trace contains k, m, ids, read depths, reason and ledger events. Resolve the selected context for one downstream QA call, using the base prompt when m=0. Replay itself makes zero model calls.

## Offline construction

1. Use the prefix feature and training helpers in `hoea/online/prefix_*.py`. For the final sparse head, restrict training rows to positive power-of-two lengths. Call `hoea.calibration.ridge(X, y, g)` with 320-dimensional paid prefix features, QA gain over direct generation and integer query-depth group IDs. Use `apply` for inference. Each nonempty group receives equal total weight.
2. The depth training routines in `hoea/online/frozen_c_depth_learning.py` construct state-dependent targets and fit the router. Keep fit and calibration data separate from evaluation queries.
3. Call `hoea.calibration.calibrate(config, evaluate, dynamic=...)` separately per budget. Supply the reference clock parameters lower, upper and scale. The callback replays the same calibration orders for each candidate with fresh ledgers and returns one pair of mean F1 and mean cost per order. Fixed searches 336 depth-clock pairs. Dynamic searches 56 clocks. The objective is mean F1 minus half its population standard deviation across orders. See `tests/test_policy.py` for callback examples.

`policies.csv` records the selected depths, clock names and budgets for 72 frozen configurations. Clock names are relative to a configuration-specific reference clock. The table alone cannot recreate a fitted policy.

## Scope

This package contains the decision code, supporting modules, offline fitting and selection routines, and synthetic tests. The public entry point is `hoea/policy.py`. Lower-level modules also retain optional research paths, including entry calibration, which this entry point leaves disabled.

Raw datasets, retrieval indexes, fitted weights, reference clock files, per-query caches, generator inference and benchmark orchestration are outside this release. Reproducing the paper tables requires those additional inputs and procedures.
