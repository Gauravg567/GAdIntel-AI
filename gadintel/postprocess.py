from __future__ import annotations

import csv
import json
import math
from datetime import date, datetime, timezone
from typing import Any

from .config import OUTPUT_CSV, SCORED_TRACE_PATH
from .data import load_data, load_scored_requests, parse_date, to_float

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


def load_json_array(cell: Any, default: str = "[]") -> list[Any]:
    text = str(cell or "").strip()
    if not text:
        return json.loads(default)
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return json.loads(default)
    return value if isinstance(value, list) else json.loads(default)


def dump_json(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def fmt_money(value: float) -> str:
    v = float(value)
    if v < 0 and v > -0.005:
        v = 0.0
    if abs(v - round(v)) < 0.005:
        return str(int(round(v)))
    return f"{v:.2f}"


def is_fixed_block(question: str) -> bool:
    q = str(question or "").lower()
    return "book at most one complete block" in q or "no partial blocks" in q


def scope_id_of(alloc: dict[str, Any]) -> str | None:
    return (alloc.get("scope") or {}).get("scope_id")


def ad_id_of(alloc: dict[str, Any]) -> str | None:
    return alloc.get("ad_variant_id")


def metric_for(
    metrics: list[dict[str, Any]],
    ad_id: str | None,
    scope_id: str | None,
) -> dict[str, Any] | None:
    for m in metrics:
        if m.get("ad_variant_id") == ad_id and (m.get("scope") or {}).get("scope_id") == scope_id:
            return m
    return None


def secondary_ok(metric: dict[str, Any] | None) -> bool:
    if not metric:
        return False
    sec = metric.get("secondary") or {}
    return sec.get("status") == "confirmed" and sec.get("meets_limit") is True


def effective_ad_limit(
    data: Any,
    ad_id: str | None,
    scope_id: str | None,
    as_of: date | None,
) -> tuple[float | None, str | None]:
    candidates: list[dict[str, Any]] = []

    for limit in data.ad_limits:
        if limit.get("ad_id") != ad_id or limit.get("scope_id") != scope_id:
            continue

        eff = parse_date(limit.get("effective_on"))
        rep = parse_date(limit.get("reported_on"))

        if as_of:
            if eff and eff > as_of:
                continue
            if rep and rep > as_of:
                continue

        candidates.append(limit)

    if not candidates:
        return None, None

    latest = max(
        candidates,
        key=lambda r: (
            parse_date(r.get("effective_on")) or date.min,
            parse_date(r.get("reported_on")) or date.min,
        ),
    )

    cap = latest.get("max_spend_usd")
    limit_id = latest.get("limit_id")

    if cap is None:
        return None, limit_id

    return to_float(cap, 0.0), limit_id


def rank_value(metric: dict[str, Any] | None, objective: str) -> float:
    if not metric:
        return -math.inf

    primary = metric.get("primary") or {}
    value = primary.get("value")

    if value is None:
        value = metric.get("qualifying_outcomes")

    try:
        v = float(value)
    except (TypeError, ValueError):
        v = -math.inf

    if objective in ("max_confirmed_outcomes", "net_value"):
        return v

    if v == -math.inf:
        return -math.inf

    return -v


def add_evidence(evidence: list[dict[str, Any]], source_id: str | None, detail: str) -> None:
    if not source_id:
        return

    for ref in evidence:
        if ref.get("source_id") == source_id:
            return

    evidence.append({"source_id": source_id, "detail": detail})


def enforce_output_constraints() -> None:
    if not OUTPUT_CSV.exists():
        raise FileNotFoundError(f"Missing output file: {OUTPUT_CSV}")

    data = load_data()
    requests = {r["case_id"]: r for r in load_scored_requests()}

    with OUTPUT_CSV.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)

    trace_events: list[dict[str, Any]] = []
    changed_count = 0

    for row in rows:
        case_id = row.get("case_id")
        req = requests.get(case_id)

        if not req:
            continue

        budget = to_float(req.get("budget_usd"), 0.0)
        as_of = req.get("as_of_date") or parse_date(req.get("as_of"))
        question = req.get("question", "")
        objective = req.get("objective", "")
        fixed = is_fixed_block(question)

        allocations = load_json_array(row.get("allocations_json"))
        metrics = load_json_array(row.get("decision_metrics_json"))
        creative = load_json_array(row.get("creative_recommendations_json"))
        comparisons = load_json_array(row.get("comparisons_json"))
        evidence = load_json_array(row.get("evidence_refs_json"))

        kept: list[dict[str, Any]] = []
        dropped: list[tuple[dict[str, Any], list[str]]] = []
        changed = False

        # Pass 1: individual feasibility.
        for raw_alloc in allocations:
            alloc = dict(raw_alloc)
            ad_id = ad_id_of(alloc)
            sid = scope_id_of(alloc)
            amount = to_float(alloc.get("allocation_usd"), 0.0)

            hard_reasons: list[str] = []
            cap_reasons: list[str] = []
            max_allowed = math.inf

            scope = data.scope_by_id.get(sid)

            if amount <= 0.005:
                hard_reasons.append("non-positive allocation")

            if not scope:
                hard_reasons.append("unknown scope")
            else:
                if int(scope.get("eligible") or 0) != 1:
                    hard_reasons.append("ineligible scope")

                scope_cap = to_float(scope.get("max_spend_usd"), 0.0)
                if amount > scope_cap + 0.01:
                    cap_reasons.append("scope cap")
                    max_allowed = min(max_allowed, scope_cap)

            ad = data.ads.get(ad_id)

            if not ad:
                hard_reasons.append("unknown ad")
            elif ad.get("ad_source") != "campaign":
                hard_reasons.append("peer ad")

            limit_cap, _limit_id = effective_ad_limit(data, ad_id, sid, as_of)
            if limit_cap is not None and amount > limit_cap + 0.01:
                cap_reasons.append("ad limit")
                max_allowed = min(max_allowed, limit_cap)

            metric = metric_for(metrics, ad_id, sid)
            if not secondary_ok(metric):
                hard_reasons.append("secondary not confirmed/passing")

            if hard_reasons:
                dropped.append((alloc, hard_reasons + cap_reasons))
                changed = True
            elif cap_reasons:
                if fixed:
                    dropped.append((alloc, cap_reasons))
                    changed = True
                else:
                    new_amount = round(max_allowed, 2)
                    if new_amount <= 0.01:
                        dropped.append((alloc, ["cap leaves no fundable amount"]))
                        changed = True
                    else:
                        alloc["allocation_usd"] = new_amount
                        kept.append(alloc)
                        changed = True
            else:
                kept.append(alloc)

        # Pass 2: fixed-block requests may fund at most one complete block.
        if fixed and len(kept) > 1:
            kept.sort(
                key=lambda a: rank_value(
                    metric_for(metrics, ad_id_of(a), scope_id_of(a)),
                    objective,
                ),
                reverse=True,
            )
            for extra in kept[1:]:
                dropped.append((extra, ["fixed-block multiple candidates"]))
            kept = kept[:1]
            changed = True

        # Pass 3: aggregate scope cap enforcement.
        scope_totals: dict[str, float] = {}
        for alloc in kept:
            sid = scope_id_of(alloc)
            if sid:
                scope_totals[sid] = scope_totals.get(sid, 0.0) + to_float(
                    alloc.get("allocation_usd"),
                    0.0,
                )

        violations: list[tuple[str, float]] = []
        for sid, total in scope_totals.items():
            scope = data.scope_by_id.get(sid)
            if not scope:
                continue
            cap = to_float(scope.get("max_spend_usd"), 0.0)
            if total > cap + 0.01:
                violations.append((sid, total - cap))

        if violations:
            if fixed:
                if kept:
                    kept.sort(
                        key=lambda a: rank_value(
                            metric_for(metrics, ad_id_of(a), scope_id_of(a)),
                            objective,
                        ),
                        reverse=True,
                    )
                    for extra in kept[1:]:
                        dropped.append((extra, ["fixed-block scope aggregate"]))
                    kept = kept[:1]
                    changed = True
            else:
                removed_indexes: set[int] = set()

                for sid, excess in violations:
                    indexes = [
                        i
                        for i, a in enumerate(kept)
                        if scope_id_of(a) == sid and i not in removed_indexes
                    ]
                    indexes.sort(
                        key=lambda i: rank_value(
                            metric_for(metrics, ad_id_of(kept[i]), sid),
                            objective,
                        )
                    )

                    remaining = excess

                    for i in indexes:
                        if remaining <= 0.01:
                            break

                        amt = to_float(kept[i].get("allocation_usd"), 0.0)
                        reduce_by = min(amt, remaining)
                        new_amt = round(amt - reduce_by, 2)

                        if new_amt <= 0.01:
                            removed_indexes.add(i)
                            remaining -= amt
                        else:
                            kept[i] = dict(kept[i])
                            kept[i]["allocation_usd"] = new_amt
                            remaining -= reduce_by

                    changed = True

                if removed_indexes:
                    for i in sorted(removed_indexes, reverse=True):
                        dropped.append((kept[i], ["scope aggregate cap"]))
                    kept = [a for i, a in enumerate(kept) if i not in removed_indexes]

        # Add evidence for cap-driven corrections.
        for alloc, reasons in dropped:
            sid = scope_id_of(alloc)
            ad_id = ad_id_of(alloc)

            if sid and sid in data.scope_by_id:
                if any("scope" in r.lower() or "aggregate" in r.lower() for r in reasons):
                    add_evidence(
                        evidence,
                        sid,
                        "Signed placement cap prevented funding the original block/allocation amount.",
                    )

            _limit_cap, limit_id = effective_ad_limit(data, ad_id, sid, as_of)
            if limit_id and any("ad limit" in r.lower() for r in reasons):
                add_evidence(
                    evidence,
                    limit_id,
                    "Ad-specific cap prevented funding the original amount.",
                )

        total_allocated = sum(to_float(a.get("allocation_usd"), 0.0) for a in kept)
        unallocated = budget - total_allocated

        if unallocated < 0 and unallocated > -0.01:
            unallocated = 0.0

        # Normalize the row.
        row["allocations_json"] = dump_json(kept)
        row["unallocated_budget_usd"] = fmt_money(unallocated)
        row["decision_metrics_json"] = dump_json(metrics)
        row["creative_recommendations_json"] = dump_json(creative)
        row["comparisons_json"] = dump_json(comparisons)
        row["evidence_refs_json"] = dump_json(evidence)

        if changed:
            changed_count += 1

            note = (
                "Constraint enforcement: fixed-block candidates were only booked as complete "
                "blocks within signed placement/ad caps; infeasible blocks were left unallocated "
                "rather than prorated."
            )

            rationale = str(row.get("rationale") or "")
            if "Constraint enforcement:" not in rationale:
                row["rationale"] = (rationale + " " + note).strip()

            trace_events.append(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "case_id": case_id,
                    "tool": "gadintel-postprocess",
                    "action": "enforce_allocation_constraints",
                    "input": {
                        "original_allocations": allocations,
                        "fixed_block": fixed,
                        "objective": objective,
                        "budget_usd": budget,
                        "as_of": str(as_of) if as_of else None,
                    },
                    "output": {
                        "kept_allocations": kept,
                        "dropped_allocations": [
                            {
                                "ad_variant_id": ad_id_of(a),
                                "scope_id": scope_id_of(a),
                                "allocation_usd": to_float(a.get("allocation_usd"), 0.0),
                                "reasons": reasons,
                            }
                            for a, reasons in dropped
                        ],
                        "total_allocated_usd": total_allocated,
                        "unallocated_budget_usd": unallocated,
                    },
                }
            )

    with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=HEADER,
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    if trace_events:
        SCORED_TRACE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with SCORED_TRACE_PATH.open("a", encoding="utf-8", newline="") as fh:
            for event in trace_events:
                fh.write(json.dumps(event, ensure_ascii=False) + "\n")

    print(f"Constraint enforcement complete: changed {changed_count} rows.")


if __name__ == "__main__":
    enforce_output_constraints()