# Token Usage and Cost Analysis

Run started: 2026-12-13T09:47:31.271122+00:00
Requests in run: 500
Execution mode: exact response-cache replay

## Final scored generation — incremental usage

- Model calls: 0
- Failed model calls: 0
- Vision model calls succeeded: 0
- Vision model calls failed: 0
- Cached responses served: 20
- API attempts: 0
- Input tokens: 0
- Output tokens: 0
- Total tokens: 0
- Average new tokens per request: 0.00
- Estimated known-price new cost: $0.0000
- Known-price new cost per request: $0.000000

| Provider | Model | New successful calls | New failed calls | Input tokens | Output tokens | Total tokens | Known-price cost USD |
|---|---|---:|---:|---:|---:|---:|---:|
| gemini | gemini-3.5-flash-lite | 0 | 0 | 0 | 0 | 0 | 0.0000 |

## Model evidence reused in this run

- Successful API/cache batch responses: 20
- Cached batch responses: 20
- Models: gemini/gemini-3.5-flash-lite

### Matched historical render-approval execution

The preceding run created the exact prompt/image-bound responses replayed here. Its recorded usage is separate from incremental final-run usage.
- Successful calls: 20; failed attempts: 1; total attempts: 21
- Input tokens: 103747; output tokens: 14832; total tokens: 118579
- Historical approval tokens per scored request: 237.16
- Historical known-price estimated cost: $0.0000

## Cumulative recovery ledger (includes earlier development runs)

- Successful calls: 259; failed calls: 12; vision failed attempts: 2
- Input tokens: 490354; output tokens: 170371; total tokens: 660725
- Attempts: 271/280

Unknown model rates are excluded from numerical cost estimates. Zero known-price cost is not evidence of free billing. Failed attempts without provider token metadata have unknown usage. Historical failed attempts remain recorded even after successful retries. The final planner uses validated approval observations, not old CSV rows. A missing or uncertain approval is never treated as authorization.
