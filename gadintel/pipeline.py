from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .config import SCORED_TRACE_PATH, TRACE_DIR
from .data import load_data, load_scored_requests
from .planner import build_plan
from .text import parse_patterns
from .writer import write_output_csv


def run() -> None:
    TRACE_DIR.mkdir(parents=True, exist_ok=True)
    data = load_data()
    requests = load_scored_requests()
    plans = []

    with SCORED_TRACE_PATH.open("w", encoding="utf-8") as trace_fh:
        for req in requests:
            patterns = parse_patterns(req["question"], req.get("as_of_date"), req.get("budget_usd", 0.0))
            plan = build_plan(req, data, patterns)
            plans.append(plan)

            trace_event = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "case_id": req["case_id"],
                "campaign_id": req.get("campaign_id"),
                "as_of": req.get("as_of"),
                "objective": req.get("objective"),
                "success_event": req.get("success_event"),
                "secondary_metric": req.get("secondary_metric"),
                "patterns": {
                    "full_budget_alternative": patterns.get("full_budget_alternative"),
                    "fixed_block": patterns.get("fixed_block"),
                    "shared_cap_ads": sorted(patterns.get("shared_cap", {}).get("ads", [])) if patterns.get("shared_cap") else [],
                    "signed_contributions": patterns.get("signed_contributions", {}),
                    "placement_approval_cue": patterns.get("placement_approval_cue"),
                    "peer_request": patterns.get("peer_request"),
                    "test_cost": patterns.get("test_cost"),
                },
                "candidate_count": len(plan.get("_candidates", [])),
                "allocations": plan.get("allocations_json"),
                "unallocated_budget_usd": plan.get("unallocated_budget_usd"),
            }
            trace_fh.write(json.dumps(trace_event, ensure_ascii=False) + "\n")

    write_output_csv(plans)
    print(f"Wrote {len(plans)} rows to output.csv")
    print(f"Wrote scored trace to {SCORED_TRACE_PATH}")