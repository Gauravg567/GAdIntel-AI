# GAdIntel AI V3 — Render-aware campaign intelligence

Every Dollar. Every Decision. Backed by Intelligence.

## Setup and reproduction

Use the original December 2026 HackerRank Orchestrate kickoff checkout, with the supplied `dataset/` intact. Extract the solution archive into the checkout's `code/` directory, keeping `code/gadintel/`, `code/evaluation/`, `code/main.py` and this README together. Run commands from the checkout root. Python 3.10+ is required (development was tested on Python 3.14 on Windows). Install dependencies with:

```powershell
python -m pip install -r code/requirements.txt
```

Set `GEMINI_API_KEY` in the current terminal securely. Do not save or include credentials in submission artifacts. For a fresh run on a new machine, authorize the Gemini calls explicitly:

```powershell
python -u code/main.py --live
```

The default provider is Gemini's OpenAI-compatible endpoint and the default model is `gemini-3.5-flash-lite`. The fresh run uses a private state directory `$HOME/GAdIntel-V3-State` (override using `--state-dir`) with a 60-attempt limit including retries. An existing state retains its existing recorded cap, not a reset. An actual provider quota response prevents further requests. Different provider responses may produce different decisions; unknown clearances are never approvals.

If the exact response cache already exists from the targeted V3 approval run on the same machine, reproduce the scored output without network requests:

```powershell
python -u code/main.py --replay
```

Replay recomputes the view sheets and exact prompt/image cache keys, runs the cached model-response interface and reruns the planner. It cannot send an API request or modify the recovery state. If a cache entry is missing or media decoding fails, the replay stops before replacing the output. The old `output.csv` is never an input to planning. Cached responses and credential files are **not** part of `code.zip`; a fresh run must obtain its own model responses through the API.

The run generates `output.csv` at checkout root, `code/evaluation/traces/scored_agent_trace.jsonl`, and `code/evaluation/usage_report.md`. The trace includes actual task-bound API/cache results, panel references, model/provider, hashes, case-specific clearances, decisions and evidence IDs. The usage report separates new final-run calls and tokens from matched earlier render-approval calls and the broader cumulative development ledger. Unknown prices and failed requests without provider token counts remain disclosed.

## Evidence and planning

The agent reads all eight SQLite sources and campaign briefs. Historical evidence is limited by the request's `as_of` date. It preserves confirmed zero and pending/undefined values, computes qualifying outcome costs, secondary rate guardrails from counts without display rounding, signed net contribution, and integer forecasts for indivisible blocks and full-budget alternatives. Scope caps, ad-specific limits, capacity and shared caps constrain rollout. Unsupported budget is held. An explicitly authorized worst-case routing bound is computed only when the request handoff matches a unique pending audit with its fixed denominator; projected upper bounds are not recorded as settled observations.

The targeted multimodal tool interprets signed placement rules, constructs image crops or video contact sheets from actual served intervals, groups identical rendered views, and queries the model in bounded batches. Each response is tied to its task, source IDs and panel timestamps/card indices. A separate clearance validator checks explicit copy/CTA requirements and provenance; clearance is applied before optimization, not after the CSV has been produced. The model does not control arithmetic or budget caps. Uncertain or missing visual observations remain unknown and block approval-dependent funding.

Completed comparisons include recorded arms, cutoff-visible deliveries and metrics. Proposed tests carry the switching rule and estimated cost when provided. Conditional zero-outcome tests are deferred unless the named cohort has settled at zero. Named benchmark extracts are cited, with event and delivery-dimension compatibility limitations; peer ads are never rollout candidates.

## Evaluation

```powershell
python code/evaluation/main.py
```

This runs the V3 audit on the actual generated output and scored trace, produces `evaluation/evaluation.md` with one verdict per case, and exits nonzero on checked violations. It verifies output identity/coverage, source IDs and cutoff dates, quantitative snapshot values, actual placement clearance binding, budget/eligibility/cap invariants, comparison arms and metrics, and test budget fields. Quantitative evidence helpers are shared with the planner, so this is not a fully independent reference optimizer. The evaluator does not inspect each original creative independently or establish that every interpretation is correct. Warnings identify unresolved clearance and unverified test/scene assumptions; the report is not a HackerRank score.

Offline allocation regression against all 37 official sample requests and 500 scored inputs:

```powershell
python code/evaluation/regression_v3_quantitative.py
```

The approval regression can additionally check a separately saved genuine approval-run artifact using `--results PATH`. No model call is made by either regression. Allocation-only sample matches do not establish complete sample answer equivalence.

## Known limitations

Video sheets sample served intervals rather than exhaustively inspect each frame or audio track. Model interpretations may be wrong; no cache hit guarantees semantic correctness. Some creative suggestions and experiment timing estimates are generic, and not every natural-language constraint has an independent oracle. The audit is an invariant check rather than a complete decision-quality score. The prior V1 phase3b module and recovery client remain in the source tree for development provenance; V3 entry point replaces that obsolete post-allocation AI path. Do not run V1 postprocessing on a V3 result.
