from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

from gadintel.config import EVAL_DIR, SAMPLE_OUTPUT_CSV, SAMPLE_REQUESTS_CSV
from gadintel.data import load_data, parse_date, to_float
from gadintel.postprocess import (
    ad_id_of,
    effective_ad_limit,
    is_fixed_block,
    load_json_array,
    metric_for,
    scope_id_of,
    secondary_ok,
)

REPORT_PATH = EVAL_DIR / "sample_regression.md"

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


def load_requests(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        requests = []
        for row in reader:
            row["budget_usd"] = to_float(row.get("budget_usd"), 0.0)
            row["as_of_date"] = parse_date(row.get("as_of"))
            row["decision_deadline_date"] = parse_date(row.get("decision_deadline"))
            requests.append(row)
        return requests


def build_id_sets(data) -> dict[str, set[str]]:
    return {
        "scope": set(data.scope_by_id.keys()),
        "outcome-report": set(data.outcome_by_id.keys()),
        "secondary-report": set(data.secondary_by_id.keys()),
        "delivery": set(data.delivery_by_id.keys()),
        "ad-limit": set(data.ad_limit_by_id.keys()),
        "ad": set(data.ads.keys()),
        "ab-test": set(data.ab_tests_by_comparison.keys()),
        "video-segment": set(data.segment_by_id.keys()),
    }


def validate_source_id(
    source_id: str,
    id_sets: dict[str, set[str]],
    request_case_ids: set[str],
) -> str | None:
    if source_id.startswith("case_"):
        if source_id not in request_case_ids:
            return f"Unknown case source_id {source_id}"
        return None

    for prefix, ids in id_sets.items():
        if prefix == "case":
            continue
        if source_id.startswith(prefix + "_"):
            if source_id not in ids:
                return f"Unknown {prefix} source_id {source_id}"
            return None

    return f"Unrecognized source_id namespace {source_id}"


def clean_cell(text: str) -> str:
    return str(text).replace("|", "/").replace("\n", " ").replace("\r", " ")


def check_sample() -> int:
    data = load_data()
    requests = load_requests(SAMPLE_REQUESTS_CSV)
    req_by_id = {r["case_id"]: r for r in requests}
    request_case_ids = set(req_by_id.keys())
    id_sets = build_id_sets(data)

    with SAMPLE_OUTPUT_CSV.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames or []
        rows = list(reader)

    results: list[dict] = []
    errors_total = 0
    warnings_total = 0

    if fieldnames != HEADER:
        errors_total += 1
        results.append(
            {
                "case_id": "GLOBAL",
                "verdict": "FAIL",
                "errors": [f"Header mismatch. Expected {HEADER}, got {fieldnames}"],
                "warnings": [],
            }
        )

    if len(rows) != len(requests):
        errors_total += 1
        results.append(
            {
                "case_id": "GLOBAL",
                "verdict": "FAIL",
                "errors": [f"Expected {len(requests)} sample rows, got {len(rows)}"],
                "warnings": [],
            }
        )

    seen_cases: set[str] = set()

    for row in rows:
        case_id = row.get("case_id", "")
        seen_cases.add(case_id)

        errors: list[str] = []
        warnings: list[str] = []

        req = req_by_id.get(case_id)
        if not req:
            errors.append(f"Unknown sample case_id {case_id}")
            results.append(
                {
                    "case_id": case_id,
                    "verdict": "FAIL",
                    "errors": errors,
                    "warnings": warnings,
                }
            )
            errors_total += len(errors)
            warnings_total += len(warnings)
            continue

        budget = to_float(req.get("budget_usd"), 0.0)
        as_of = req.get("as_of_date")
        question = req.get("question", "")
        objective = req.get("objective", "")
        fixed = is_fixed_block(question)

        try:
            allocations = load_json_array(row.get("allocations_json"))
            metrics = load_json_array(row.get("decision_metrics_json"))
            creative = load_json_array(row.get("creative_recommendations_json"))
            comparisons = load_json_array(row.get("comparisons_json"))
            evidence = load_json_array(row.get("evidence_refs_json"))
        except Exception as exc:
            errors.append(f"JSON parse error: {exc}")
            results.append(
                {
                    "case_id": case_id,
                    "verdict": "FAIL",
                    "errors": errors,
                    "warnings": warnings,
                }
            )
            errors_total += len(errors)
            warnings_total += len(warnings)
            continue

        unallocated = to_float(row.get("unallocated_budget_usd"), 0.0)
        allocated_sum = sum(to_float(a.get("allocation_usd"), 0.0) for a in allocations)

        if abs(allocated_sum + unallocated - budget) > 0.01:
            errors.append(
                f"Budget reconciliation failed: allocated {allocated_sum} + "
                f"unallocated {unallocated} != budget {budget}"
            )

        if fixed and len(allocations) > 1:
            errors.append("Fixed-block request has more than one allocation")

        scope_totals: dict[str, float] = {}

        for alloc in allocations:
            ad_id = ad_id_of(alloc)
            sid = scope_id_of(alloc)
            amount = to_float(alloc.get("allocation_usd"), 0.0)

            if amount <= 0:
                errors.append(f"Non-positive allocation for {ad_id}/{sid}")
                continue

            ad = data.ads.get(ad_id)
            if not ad:
                errors.append(f"Unknown ad_id {ad_id}")
                continue

            if ad.get("ad_source") != "campaign":
                errors.append(f"Peer ad {ad_id} received rollout allocation")

            scope = data.scope_by_id.get(sid)
            if not scope:
                errors.append(f"Unknown scope_id {sid}")
                continue

            if int(scope.get("eligible") or 0) != 1:
                errors.append(f"Ineligible scope {sid} received allocation")

            scope_cap = to_float(scope.get("max_spend_usd"), 0.0)
            if amount > scope_cap + 0.01:
                errors.append(f"Allocation {amount} exceeds scope cap for {sid}")

            scope_totals[sid] = scope_totals.get(sid, 0.0) + amount

            limit_cap, _limit_id = effective_ad_limit(data, ad_id, sid, as_of)
            if limit_cap is not None and amount > limit_cap + 0.01:
                errors.append(
                    f"Allocation {amount} exceeds ad-limit cap {limit_cap} for {ad_id}/{sid}"
                )

            metric = metric_for(metrics, ad_id, sid)
            if not metric:
                warnings.append(f"No decision metric found for funded pair {ad_id}/{sid}")
            elif not secondary_ok(metric):
                errors.append(
                    f"Funded pair {ad_id}/{sid} has non-confirmed or failing secondary metric"
                )

        for sid, total in scope_totals.items():
            scope = data.scope_by_id.get(sid)
            if not scope:
                continue
            cap = to_float(scope.get("max_spend_usd"), 0.0)
            if total > cap + 0.01:
                errors.append(f"Aggregate allocation {total} exceeds scope cap for {sid}")

        for comp in comparisons:
            status = comp.get("status")

            if status == "analyzed":
                cid = comp.get("comparison_id")
                if not cid or cid not in id_sets["ab-test"]:
                    errors.append(f"Analyzed comparison uses unknown comparison_id {cid}")

                for key in ("arms", "varied", "held_fixed"):
                    if key in comp and not isinstance(comp[key], list):
                        warnings.append(f"Analyzed comparison {key} is not a list")

            elif status == "proposed":
                if comp.get("comparison_id") is not None:
                    errors.append("Proposed comparison must have null comparison_id")

                if not comp.get("decision_rule"):
                    errors.append("Proposed comparison missing decision_rule")

                for key in ("arms", "varied", "held_fixed"):
                    if key in comp and not isinstance(comp[key], list):
                        warnings.append(f"Proposed comparison {key} is not a list")

            else:
                warnings.append(f"Unknown comparison status {status}")

        for ref in evidence:
            sid = ref.get("source_id")
            if not sid:
                warnings.append("Evidence ref missing source_id")
                continue

            issue = validate_source_id(sid, id_sets, request_case_ids)
            if issue:
                errors.append(issue)

        if not evidence:
            warnings.append("No evidence refs")

        if not row.get("rationale"):
            warnings.append("Empty rationale")

        verdict = "PASS"
        if errors:
            verdict = "FAIL"
        elif warnings:
            verdict = "WARN"

        errors_total += len(errors)
        warnings_total += len(warnings)

        results.append(
            {
                "case_id": case_id,
                "verdict": verdict,
                "errors": errors,
                "warnings": warnings,
            }
        )

    missing = request_case_ids - seen_cases
    if missing:
        errors_total += 1
        results.append(
            {
                "case_id": "GLOBAL",
                "verdict": "FAIL",
                "errors": [f"Missing sample case_ids: {sorted(missing)}"],
                "warnings": [],
            }
        )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Sample Output Regression Report",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Summary",
        "",
        f"- Sample rows evaluated: {len(rows)}",
        f"- Errors: {errors_total}",
        f"- Warnings: {warnings_total}",
        "",
        "## Verdicts",
        "",
        "| case_id | verdict | errors | warnings |",
        "|---|---|---:|---:|",
    ]

    for item in results:
        err = clean_cell("; ".join(item.get("errors", [])) or "-")
        warn = clean_cell("; ".join(item.get("warnings", [])) or "-")
        lines.append(f"| {item['case_id']} | {item['verdict']} | {err} | {warn} |")

    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Sample regression complete: {len(rows)} rows, {errors_total} errors, {warnings_total} warnings")
    print(f"Wrote {REPORT_PATH}")

    return errors_total


if __name__ == "__main__":
    exit_code = 1 if check_sample() > 0 else 0
    sys.exit(exit_code)