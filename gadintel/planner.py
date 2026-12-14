from __future__ import annotations

import math
import re
from datetime import timedelta
from typing import Any

from .data import DataStore, parse_date, to_float
from .metrics import build_candidates, is_normal_fundable, compute_outcome_evidence, compute_secondary_evidence, compute_primary_metric
from .text import format_ms
from .reasoning_v3 import apply_bounded_audit, annotate_benchmark, conditional_target


def build_plan(req: dict[str, Any], data: DataStore, patterns: dict[str, Any], *, approval_index: dict | None = None) -> dict[str, Any]:
    as_of = req.get("as_of_date")
    budget = to_float(req.get("budget_usd"), 0.0)
    candidates = build_candidates(req, data, patterns)
    if approval_index is not None:
        from .approval_gate_v3 import apply_approval
        apply_approval(req, candidates, approval_index)

    audit_note = apply_bounded_audit(req, data, candidates)
    if patterns.get("full_budget_alternative"):
        allocations, unallocated, chosen = allocate_full_budget(req, data, patterns, candidates, budget)
    elif patterns.get("fixed_block"):
        allocations, unallocated, chosen = allocate_fixed_block(req, data, patterns, candidates, budget)
    else:
        allocations, unallocated, chosen = allocate_normal(req, data, patterns, candidates, budget)

    decision_metrics = build_decision_metrics(req, candidates, patterns)
    comparisons = build_comparisons(req, data, patterns, candidates, allocations, unallocated, as_of)
    creative_recommendations = build_creative_recommendations(req, data, patterns, candidates, allocations, comparisons)
    evidence_refs = build_evidence_refs(req, data, patterns, candidates, allocations, comparisons, creative_recommendations)
    rationale = build_rationale(req, patterns, candidates, allocations, unallocated, comparisons, creative_recommendations)

    benchmark_refs, benchmark_note = annotate_benchmark(req, data, candidates)
    evidence_refs.extend(benchmark_refs)
    rationale += audit_note + benchmark_note
    conditional, target = conditional_target(req, candidates)
    if conditional:
        rationale += (" Follow-up test permitted: the named cohort has a confirmed zero outcome count." if target else " Defer the requested follow-up test: the named cohort has not established a confirmed zero outcome count.")
    if approval_index is not None:
        from .approval_gate_v3 import approval_annotations
        approval_refs, approval_note = approval_annotations(candidates, allocations)
        evidence_refs.extend(approval_refs)
        if approval_note:
            rationale += " Current placement clearance: " + approval_note

    return {
        "case_id": req["case_id"],
        "allocations_json": allocations,
        "unallocated_budget_usd": unallocated,
        "decision_metrics_json": decision_metrics,
        "creative_recommendations_json": creative_recommendations,
        "comparisons_json": comparisons,
        "evidence_refs_json": evidence_refs,
        "rationale": rationale,
        "_chosen": chosen,
        "_candidates": candidates,
    }


def allocate_normal(
    req: dict[str, Any],
    data: DataStore,
    patterns: dict[str, Any],
    candidates: list[dict[str, Any]],
    budget: float,
) -> tuple[list[dict[str, Any]], float, list[dict[str, Any]]]:
    fundable = [c for c in candidates if is_normal_fundable(c, req)]
    shared_cap = patterns.get("shared_cap")
    shared_ads = set(shared_cap.get("ads", [])) if shared_cap else set()
    shared_amount = float(shared_cap.get("amount", math.inf)) if shared_cap else math.inf

    def sort_key(c):
        score = c.get("score")
        if score is None:
            score = -math.inf
        objective = req.get("objective")
        primary_value = c.get("primary", {}).get("value")
        if objective == "cost_per_outcome":
            return (-score, primary_value if primary_value is not None else math.inf)
        return (-score, -(primary_value if primary_value is not None else 0.0))

    fundable.sort(key=sort_key)

    remaining = budget
    scope_remaining = {c["scope"]["scope_id"]: c["scope_cap"] for c in candidates}
    shared_used = 0.0
    allocations = []
    chosen = []

    for cand in fundable:
        if remaining <= 0.0001:
            break
        scope_id = cand["scope"]["scope_id"]
        scope_rem = scope_remaining.get(scope_id, 0.0)
        ad_cap = cand.get("ad_limit_cap", math.inf)
        caps = [remaining, scope_rem, ad_cap]

        if cand["ad_variant_id"] in shared_ads:
            caps.append(max(0.0, shared_amount - shared_used))

        cap = min(caps)
        if cap <= 0.0001:
            continue

        amount = int(math.floor(cap + 1e-9))
        if amount <= 0:
            continue

        allocations.append({
            "ad_variant_id": cand["ad_variant_id"],
            "scope": {"scope_id": scope_id},
            "allocation_usd": amount,
        })
        chosen.append(cand)
        remaining -= amount
        scope_remaining[scope_id] = scope_rem - amount
        if cand["ad_variant_id"] in shared_ads:
            shared_used += amount

    unallocated = round(remaining, 2)
    if abs(unallocated - round(unallocated)) < 1e-9:
        unallocated = int(round(unallocated))
    return allocations, unallocated, chosen


def allocate_full_budget(
    req: dict[str, Any],
    data: DataStore,
    patterns: dict[str, Any],
    candidates: list[dict[str, Any]],
    budget: float,
) -> tuple[list[dict[str, Any]], float, list[dict[str, Any]]]:
    signed = patterns.get("signed_contributions", {})
    incentive = to_float(req.get("incentive_cost_usd"), 0.0)
    eligible = []

    for cand in candidates:
        ad_id = cand["ad_variant_id"]
        contribution = signed.get(ad_id)
        # Signed financial terms are also supplied in the current ad-limit record.
        quote = re.search(r"Contribution is \$([0-9]+(?:\.[0-9]+)?) per qualifying (?:order|unit)", str(cand.get("ad_limit_reason") or ""), re.I)
        if contribution is None and quote:
            contribution = float(quote.group(1))
        if not cand.get("placement_ok", True) or cand.get("outcome_status") != "confirmed":
            continue
        if contribution is None:
            continue
        if cand.get("secondary", {}).get("status") != "confirmed":
            continue
        if cand.get("secondary", {}).get("meets_limit") is not True:
            continue
        spend = cand.get("spend_usd", 0.0)
        outcomes = cand.get("qualifying_outcomes")
        if spend <= 0 or outcomes is None or outcomes <= 0:
            continue
        if cand.get("scope_cap", 0) < budget - 1e-9:
            continue
        ad_cap = cand.get("ad_limit_cap", math.inf)
        if ad_cap < budget - 1e-9:
            continue

        projected_outcomes = int(math.floor(budget * (outcomes / spend)))
        net = (float(contribution) - float(incentive)) * projected_outcomes - budget
        cand["projected_outcomes"] = projected_outcomes
        cand["signed_contribution_usd"] = float(contribution)
        cand["incentive_cost_usd"] = float(incentive)
        cand["reservation_price_usd"] = float(budget)
        cand["projected_net_value_usd"] = round(net, 2)
        cand["primary"] = {
            "name": "net_value",
            "unit": "USD",
            "value": round(net, 2),
            "status": "projected",
            "success_event": req.get("success_event"),
            "projected_outcomes": projected_outcomes,
            "signed_contribution_usd": float(contribution),
            "incentive_cost_usd": float(incentive),
            "reservation_price_usd": float(budget),
            "historical_spend_usd": spend,
            "historical_qualifying_outcomes": outcomes,
        }
        if net > 0:
            eligible.append(cand)

    eligible.sort(key=lambda c: -(c.get("projected_net_value_usd") or -math.inf))

    if not eligible:
        return [], int(round(budget)) if abs(budget - round(budget)) < 1e-9 else budget, []

    chosen = eligible[0]
    allocations = [{
        "ad_variant_id": chosen["ad_variant_id"],
        "scope": {"scope_id": chosen["scope"]["scope_id"]},
        "allocation_usd": round(budget, 2),
    }]
    unallocated = round(budget - allocations[0]["allocation_usd"], 2)
    if abs(unallocated - round(unallocated)) < 1e-9:
        unallocated = int(round(unallocated))
    return allocations, unallocated, [chosen]


def allocate_fixed_block(
    req: dict[str, Any],
    data: DataStore,
    patterns: dict[str, Any],
    candidates: list[dict[str, Any]],
    budget: float,
) -> tuple[list[dict[str, Any]], float, list[dict[str, Any]]]:
    eligible = []

    for cand in candidates:
        if cand.get("secondary", {}).get("status") != "confirmed":
            continue
        if cand.get("secondary", {}).get("meets_limit") is not True:
            continue
        spend = cand.get("spend_usd", 0.0)
        outcomes = cand.get("qualifying_outcomes")
        if spend <= 0 or outcomes is None or outcomes <= 0:
            continue

        if not cand.get("placement_ok", True) or cand.get("outcome_status") != "confirmed":
            continue
        ad_cap = cand.get("ad_limit_cap", math.inf)
        quote = re.search(r"Signed indivisible booking.*?\$([0-9]+(?:\.[0-9]+)?) total", str(cand.get("ad_limit_reason") or ""), re.I)
        block_amount = float(quote.group(1)) if quote else ad_cap
        if not math.isfinite(block_amount) or block_amount <= 0:
            continue
        if block_amount > min(budget, cand.get("scope_cap", 0.0), ad_cap) + 1e-9:
            continue

        projected_outcomes = int(math.floor(block_amount * (outcomes / spend)))
        cand["block_amount_usd"] = round(block_amount, 2)
        cand["projected_outcomes"] = projected_outcomes
        cand["primary"] = {
            "name": "max_confirmed_outcomes",
            "unit": "count",
            "value": projected_outcomes,
            "status": "projected",
            "success_event": req.get("success_event"),
            "block_amount_usd": round(block_amount, 2),
            "historical_spend_usd": spend,
            "historical_qualifying_outcomes": outcomes,
        }
        eligible.append(cand)

    eligible.sort(key=lambda c: -(c.get("projected_outcomes") or 0))

    if not eligible:
        unallocated = round(budget, 2)
        if abs(unallocated - round(unallocated)) < 1e-9:
            unallocated = int(round(unallocated))
        return [], unallocated, []

    chosen = eligible[0]
    amount = chosen["block_amount_usd"]
    allocations = [{
        "ad_variant_id": chosen["ad_variant_id"],
        "scope": {"scope_id": chosen["scope"]["scope_id"]},
        "allocation_usd": amount,
    }]
    unallocated = round(budget - amount, 2)
    if abs(unallocated - round(unallocated)) < 1e-9:
        unallocated = int(round(unallocated))
    return allocations, unallocated, [chosen]


def build_decision_metrics(req: dict[str, Any], candidates: list[dict[str, Any]], patterns: dict[str, Any]) -> list[dict[str, Any]]:
    metrics = []
    for cand in sorted(candidates, key=lambda c: (c["scope"]["scope_id"], c["ad_variant_id"])):
        item = {
            "ad_variant_id": cand["ad_variant_id"],
            "scope": {"scope_id": cand["scope"]["scope_id"]},
            "spend_usd": cand.get("spend_usd"),
            "qualifying_outcomes": cand.get("qualifying_outcomes"),
            "primary": cand.get("primary", {}),
            "secondary": {
                "name": cand.get("secondary", {}).get("name"),
                "unit": cand.get("secondary", {}).get("unit", "percent"),
                "value": cand.get("secondary", {}).get("value"),
                "status": cand.get("secondary", {}).get("status"),
                "operator": cand.get("secondary", {}).get("operator"),
                "limit": cand.get("secondary", {}).get("limit"),
                "meets_limit": cand.get("secondary", {}).get("meets_limit"),
            },
        }
        if cand.get("secondary", {}).get("numerator") is not None:
            item["secondary"]["numerator"] = cand["secondary"]["numerator"]
        if cand.get("secondary", {}).get("denominator") is not None:
            item["secondary"]["denominator"] = cand["secondary"]["denominator"]
        if cand.get("audit_bound"):
            item["secondary"]["audit_bound"] = cand["audit_bound"]
        metrics.append(item)
    return metrics


def build_comparisons(
    req: dict[str, Any],
    data: DataStore,
    patterns: dict[str, Any],
    candidates: list[dict[str, Any]],
    allocations: list[dict[str, Any]],
    unallocated: float,
    as_of,
) -> list[dict[str, Any]]:
    comparisons = []
    case_scopes = {s["scope_id"] for s in data.scopes_by_case.get(req["case_id"], [])}

    for comparison_id, arms in data.ab_tests_by_comparison.items():
        reported_dates = [parse_date(a.get("reported_on")) for a in arms]
        if any(d is not None and d > as_of for d in reported_dates):
            continue
        arm_delivery_scopes = {
            data.delivery_by_id.get(a.get("delivery_id"), {}).get("scope_id")
            for a in arms
        }
        if not arm_delivery_scopes.intersection(case_scopes):
            continue

        arm_results = []
        varied_terms = []
        held_terms = []
        changed_blob = " ".join(str(a.get("changed_element", "")) for a in arms).lower()
        held_blob = " ".join(str(a.get("held_fixed", "")) for a in arms).lower()

        for term in ["video", "text", "flavor", "composition", "opening", "copy", "cta", "image", "caption"]:
            if term in changed_blob:
                varied_terms.append(term)
        if not varied_terms:
            varied_terms = ["creative treatment"]

        for term in ["copy", "CTA", "offer", "audience", "placement", "spend", "dates", "price", "destination"]:
            if term.lower() in held_blob:
                held_terms.append(term)
        if not held_terms:
            held_terms = []

        grouped = {}
        for arm in arms:
            grouped.setdefault(arm["arm_id"], []).append(arm["delivery_id"])
        # Do not call a one-arm or future-delivery comparison complete.
        if len(grouped) < 2 or any(
            did not in data.delivery_by_id or parse_date(data.delivery_by_id[did].get("delivery_date")) is None
            or parse_date(data.delivery_by_id[did]["delivery_date"]) > as_of
            for ids in grouped.values() for did in ids
        ):
            continue
        finding_parts = []
        for arm_id, ids in grouped.items():
            ids = list(dict.fromkeys(ids))
            outcome = compute_outcome_evidence(req, data, ids, as_of)
            primary = compute_primary_metric(req, outcome, outcome["spend_usd"])
            secondary = compute_secondary_evidence(req, data, ids, as_of)
            result = {"arm_id": arm_id, "delivery_ids": ids, "spend_usd": outcome["spend_usd"],
                      "qualifying_outcomes": outcome["qualifying_outcomes"], "primary": primary, "secondary": secondary,
                      "outcome_report_ids": outcome["report_ids"]}
            arm_results.append(result)
            finding_parts.append(f"{arm_id} ({', '.join(ids)}): ${outcome['spend_usd']} spend; qualifying outcomes {outcome['qualifying_outcomes']} ({outcome['status']}); {primary['name']}={primary['value']} {primary['unit']} ({primary['status']}); {secondary['name']}={secondary['value']}% ({secondary['numerator']}/{secondary['denominator']}, {secondary['status']}, meets limit={secondary['meets_limit']}).")
        finding_parts.append("Use the full-arm results; do not assign causal credit to an individual creative element unless the recorded controls isolate it.")
        finding = " ".join(finding_parts)

        comparisons.append({
            "status": "analyzed",
            "comparison_id": comparison_id,
            "arms": list(grouped),
            "arm_results": arm_results,
            "varied": varied_terms,
            "held_fixed": held_terms,
            "finding": finding,
        })

    conditional, target = conditional_target(req, candidates)
    if (not conditional or target is not None) and (patterns.get("should_propose_test") or patterns.get("draft_question") or patterns.get("peer_request")):
        proposed = build_proposed_comparison(req, patterns, candidates, allocations, unallocated, as_of)
        if proposed:
            comparisons.append(proposed)

    return comparisons


def build_proposed_comparison(
    req: dict[str, Any],
    patterns: dict[str, Any],
    candidates: list[dict[str, Any]],
    allocations: list[dict[str, Any]],
    unallocated: float,
    as_of,
) -> dict[str, Any] | None:
    funded_ad = allocations[0]["ad_variant_id"] if allocations else None
    base_cand = None
    for cand in candidates:
        if funded_ad and cand["ad_variant_id"] == funded_ad:
            base_cand = cand
            break
    if base_cand is None and candidates:
        base_cand = candidates[0]
    conditional, target = conditional_target(req, candidates)
    if conditional:
        base_cand = target
    if base_cand is None:
        return None

    draft = patterns.get("draft_question")
    if draft:
        varied = [draft]
    elif patterns.get("peer_request"):
        varied = ["peer-inspired creative detail"]
    else:
        varied = ["creative message"]

    held_fixed = ["audience", "placement", "offer", "spend"]
    if not any(v in ["copy", "primary copy"] for v in varied):
        held_fixed.append("copy")
    if not any("cta" in str(v).lower() for v in varied):
        held_fixed.append("CTA")

    objective = req.get("objective")
    secondary = req.get("secondary_metric")
    operator = req.get("secondary_operator")
    limit = req.get("secondary_limit_pct")

    if objective == "cost_per_outcome":
        primary_clause = "cost per qualifying outcome falls"
    elif objective == "max_confirmed_outcomes":
        primary_clause = "confirmed qualifying outcomes rise"
    else:
        primary_clause = "net value rises"

    decision_rule = (
        f"Switch if the variant improves {primary_clause} and {secondary} stays {operator} {limit}% "
        "after both arms settle."
    )

    proposed = {
        "status": "proposed",
        "comparison_id": None,
        "arms": [
            f"Current {base_cand['ad_variant_id']}",
            f"{base_cand['ad_variant_id']} with proposed change",
        ],
        "varied": varied,
        "held_fixed": held_fixed,
        "decision_rule": decision_rule,
    }

    test_cost = patterns.get("test_cost") or {}
    if test_cost.get("estimated_cost_usd") is not None:
        proposed["estimated_cost_usd"] = test_cost["estimated_cost_usd"]
        proposed["available_for_test_usd"] = unallocated
        proposed["fits_budget"] = float(test_cost["estimated_cost_usd"]) <= float(unallocated) + 1e-9

    deadline = patterns.get("result_deadline")
    if deadline is not None and as_of is not None:
        settlement_lag = timedelta(days=14)
        proposed["fits_deadline"] = deadline >= as_of + settlement_lag
        proposed["result_deadline"] = deadline.isoformat()

    return proposed


def build_creative_recommendations(
    req: dict[str, Any],
    data: DataStore,
    patterns: dict[str, Any],
    candidates: list[dict[str, Any]],
    allocations: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    recs = []
    funded_ad = allocations[0]["ad_variant_id"] if allocations else None
    base_cand = None
    for cand in candidates:
        if funded_ad and cand["ad_variant_id"] == funded_ad:
            base_cand = cand
            break
    if base_cand is None and candidates:
        base_cand = candidates[0]
    conditional, target = conditional_target(req, candidates)
    if conditional:
        base_cand = target
    if base_cand is None:
        return recs

    if patterns.get("peer_request"):
        peer_ad = find_peer_ad(req, data, patterns)
        if peer_ad:
            peer_copy = str(peer_ad.get("ad_copy") or "")[:180]
            recs.append({
                "ad_variant_id": base_cand["ad_variant_id"],
                "element": "peer-inspired creative detail",
                "reference": peer_copy,
                "proposed_change": f"Test a client variant inspired by the peer detail: {peer_copy}",
                "reason": "The peer creative supplies a concrete visual or copy cue worth isolating in a client-controlled test.",
                "source_id": peer_ad["ad_id"],
            })
            return recs

    segment_rec = build_video_segment_recommendation(base_cand, data, req)
    if segment_rec:
        recs.append(segment_rec)
        return recs

    draft = patterns.get("draft_question")
    ad_copy = str(base_cand.get("ad_row", {}).get("ad_copy") or "")
    element = "primary copy"
    if draft and "opening" in draft.lower():
        element = "opening shot"
    elif draft and ("image" in draft.lower() or "visual" in draft.lower()):
        element = "visual composition"

    proposed_change = draft or "Test a clearer next-step instruction."
    reference = ad_copy[:180] if ad_copy else base_cand["ad_variant_id"]

    recs.append({
        "ad_variant_id": base_cand["ad_variant_id"],
        "element": element,
        "reference": reference,
        "proposed_change": proposed_change,
        "reason": "The recommendation follows from the cited creative detail and the request's test question.",
        "source_id": base_cand["ad_variant_id"],
    })
    return recs


def find_peer_ad(req: dict[str, Any], data: DataStore, patterns: dict[str, Any]) -> dict[str, Any] | None:
    q = patterns.get("raw_question", "").lower()
    for ad_id, ad in data.ads.items():
        if ad.get("ad_source") != "peer":
            continue
        brand = str(ad.get("brand", "")).lower()
        if brand and brand in q:
            return ad
    return None


def build_video_segment_recommendation(cand: dict[str, Any], data: DataStore, req: dict[str, Any]) -> dict[str, Any] | None:
    best_segment = None
    best_rate = -1.0
    for did in cand.get("delivery_ids", []):
        for seg in data.segments_by_delivery.get(did, []):
            if parse_date(seg.get("reported_on")) is None or parse_date(seg.get("reported_on")) > req["as_of_date"]:
                continue
            starts = seg.get("playbacks_at_start") or 0
            clicks = seg.get("cta_clicks")
            if starts <= 0 or clicks is None:
                continue
            rate = clicks / starts
            if rate > best_rate:
                best_rate = rate
                best_segment = seg
    if not best_segment:
        return None

    start = format_ms(best_segment.get("segment_start_ms", 0))
    end = format_ms(best_segment.get("segment_end_ms", 0))
    reference = f"{start}-{end}"
    return {
        "ad_variant_id": cand["ad_variant_id"],
        "element": "opening shot",
        "reference": reference,
        "proposed_change": f"Open with the segment at {reference}.",
        "reason": (
            f"The segment drew {best_segment.get('cta_clicks')} CTA clicks from "
            f"{best_segment.get('playbacks_at_start')} playbacks at segment start."
        ),
        "source_id": best_segment.get("segment_report_id"),
    }


def build_evidence_refs(
    req: dict[str, Any],
    data: DataStore,
    patterns: dict[str, Any],
    candidates: list[dict[str, Any]],
    allocations: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
    creative_recommendations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    refs = []
    seen = set()

    def add(source_id: str | None, detail: str):
        if not source_id:
            return
        key = (source_id, detail)
        if key in seen:
            return
        seen.add(key)
        refs.append({"source_id": source_id, "detail": detail})

    add(req["case_id"], f"{req.get('budget_usd')} budget, {req.get('objective')} objective, {req.get('secondary_metric')} {req.get('secondary_operator')} {req.get('secondary_limit_pct')}%")

    brief = data.briefs_by_campaign.get(req.get("campaign_id"), {})
    if brief:
        add(req["campaign_id"], f"Campaign brief {brief['file']}: " + " ".join(line.strip() for line in brief["text"].splitlines() if "**Primary metric**" in line or "**Qualifying outcome**" in line))

    for cand in candidates:
        if cand.get("ad_limit_id"):
            add(cand["ad_limit_id"], cand.get("ad_limit_reason") or f"Active cap {cand.get('ad_limit_cap')}")
        for rid in cand.get("outcome_report_ids", []):
            report = data.outcome_by_id.get(rid, {})
            add(rid, f"{report.get('event')}: count={report.get('count')}, reported {report.get('reported_on')}, settles {report.get('settles_on')}; delivery {report.get('delivery_id')}.")
        for rid in cand.get("secondary_report_ids", []):
            report = data.secondary_by_id.get(rid, {})
            add(rid, f"{report.get('metric')}: {report.get('numerator')}/{report.get('denominator')}; window {report.get('window_days')} days; reported {report.get('reported_on')}, settles {report.get('settles_on')}.")
        for did in cand.get("delivery_ids", []):
            delivery = data.delivery_by_id.get(did, {})
            add(did, f"{cand['ad_variant_id']} delivery evidence: spend {delivery.get('spend_usd')}, impressions {delivery.get('impressions')}, clicks {delivery.get('clicks')}")

    for alloc in allocations:
        scope_id = alloc["scope"]["scope_id"]
        scope = data.scope_by_id.get(scope_id, {})
        add(scope_id, f"Eligible placement {scope.get('region') or scope.get('country')}; spend cap {scope.get('max_spend_usd')}")
        for cand in candidates:
            if cand["ad_variant_id"] == alloc["ad_variant_id"] and cand["scope"]["scope_id"] == scope_id:
                if cand.get("ad_limit_id"):
                    add(cand["ad_limit_id"], cand.get("ad_limit_reason") or f"Ad/scope cap {cand.get('ad_limit_cap')}")
                add(cand["ad_variant_id"], f"Client creative: {str(cand.get('ad_row', {}).get('ad_copy', ''))[:140]}")

    for comp in comparisons:
        if comp.get("comparison_id"):
            add(comp["comparison_id"], "Completed A/B comparison evidence")
            for arm in comp.get("arm_results", []):
                for did in arm["delivery_ids"]:
                    add(did, f"{arm['arm_id']} delivery used in completed comparison")
                for rid in arm["outcome_report_ids"]:
                    add(rid, f"{arm['arm_id']} qualifying outcome snapshot")
                for rid in arm["secondary"]["report_ids"]:
                    add(rid, f"{arm['arm_id']} secondary snapshot")

    for rec in creative_recommendations:
        if rec.get("source_id"):
            add(rec["source_id"], "Creative recommendation source")

    return refs


def build_rationale(
    req: dict[str, Any],
    patterns: dict[str, Any],
    candidates: list[dict[str, Any]],
    allocations: list[dict[str, Any]],
    unallocated: float,
    comparisons: list[dict[str, Any]],
    creative_recommendations: list[dict[str, Any]],
) -> str:
    if allocations:
        parts = []
        for alloc in allocations:
            cand = next((c for c in candidates if c["ad_variant_id"] == alloc["ad_variant_id"] and c["scope"]["scope_id"] == alloc["scope"]["scope_id"]), None)
            primary = cand.get("primary", {}) if cand else {}
            secondary = cand.get("secondary", {}) if cand else {}
            parts.append(
                f"Fund {alloc['ad_variant_id']} in {alloc['scope']['scope_id']} for ${alloc['allocation_usd']}; "
                f"primary {primary.get('name')}={primary.get('value')}, secondary {secondary.get('name')}={secondary.get('value')} meets limit."
            )
        rationale = " ".join(parts)
    else:
        pending = [c for c in candidates if c.get("secondary", {}).get("status") == "pending"]
        failing = [c for c in candidates if c.get("secondary", {}).get("meets_limit") is False]
        if pending:
            rationale = "Hold the spend. Required secondary evidence is pending at the cutoff, so no booking can be committed today."
        elif failing:
            rationale = "Hold the spend. Settled secondary evidence does not clear the client limit."
        else:
            rationale = "Hold the spend. No eligible placement has sufficient settled evidence under the client limit."

    if unallocated not in (0, 0.0):
        rationale += f" Remaining unallocated budget is ${unallocated}."

    if patterns.get("shared_cap"):
        rationale += " A shared cap constrains the named ads together."

    if patterns.get("full_budget_alternative"):
        rationale += " Full-budget alternatives were projected from signed contribution terms."

    if patterns.get("fixed_block"):
        rationale += " Only complete signed blocks within both the scope and booking caps were considered; at most one may be funded."
    if patterns.get("require_zero_live_mode_misroutes"):
        for cand in candidates:
            audit = cand.get("extra_audit") or {}
            rationale += f" {cand['ad_variant_id']} separate live-mode audit: {audit.get('numerator')}/{audit.get('denominator')} misroutes ({audit.get('status')}); zero-misroute check {audit.get('meets_limit')}."

    if comparisons:
        proposed = [c for c in comparisons if c.get("status") == "proposed"]
        analyzed = [c for c in comparisons if c.get("status") == "analyzed"]
        if analyzed:
            rationale += " Completed comparison evidence is cited where relevant."
        if proposed:
            rationale += " A controlled follow-up test is proposed where the request calls for more evidence."

    if creative_recommendations:
        rationale += " The creative recommendation is tied to cited creative evidence."

    return rationale