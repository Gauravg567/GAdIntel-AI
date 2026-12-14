from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from .config import OUTPUT_CSV

HEADER = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def json_cell(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def write_output_csv(plans: list[dict[str, Any]], path: Path = OUTPUT_CSV) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(HEADER)
        for plan in plans:
            writer.writerow([
                plan["case_id"],
                json_cell(plan["allocations_json"]),
                plan["unallocated_budget_usd"],
                json_cell(plan["decision_metrics_json"]),
                json_cell(plan["creative_recommendations_json"]),
                json_cell(plan["comparisons_json"]),
                json_cell(plan["evidence_refs_json"]),
                plan["rationale"],
            ])