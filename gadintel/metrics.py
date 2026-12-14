from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from .data import DataStore, parse_date, to_float
from .text import cue_matches


@dataclass
class ReportSelection:
    report_id: str | None
    status: str
    value: float | None
    numerator: int | None = None
    denominator: int | None = None
    detail: str = ""


def latest_report(rows: list[dict[str, Any]], as_of, key: str = "reported_on") -> dict[str, Any] | None:
    eligible = []
    for row in rows:
        reported = parse_date(row.get(key))
        if reported is not None and as_of is not None and reported <= as_of:
            eligible.append(row)
    if not eligible:
        return None
    return max(eligible, key=lambda r: parse_date(r.get(key)) or parse_date("1970-01-01"))


def compute_outcome_evidence(
    req: dict[str, Any],
    data: DataStore,
    delivery_ids: list[str],
    as_of,
) -> dict[str, Any]:
    success_event = req.get("success_event")
    total_count = 0
    confirmed = False
    pending = False
    unavailable = False
    report_ids: list[str] = []
    spend = 0.0

    for did in delivery_ids:
        delivery = data.delivery_by_id.get(did)
        if not delivery:
            continue
        spend += to_float(delivery.get("spend_usd"), 0.0)

        rows = [
            r for r in data.outcomes_by_delivery.get(did, [])
            if r.get("event") == success_event
        ]
        rep = latest_report(rows, as_of)
        if rep is None:
            unavailable = True
            continue

        report_ids.append(rep["report_id"])
        count = rep.get("count")
        settles_on = parse_date(rep.get("settles_on"))

        if count is None or (settles_on is not None and as_of is not None and settles_on > as_of):
            if settles_on is not None and as_of is not None and settles_on > as_of:
                pending = True
            else:
                unavailable = True
        else:
            confirmed = True
            total_count += int(count)

    if confirmed and not pending and not unavailable:
        status = "confirmed"
    elif pending:
        status = "pending"
    elif unavailable:
        status = "unavailable"
    else:
        status = "unavailable"

    return {
        "qualifying_outcomes": total_count if confirmed else None,
        "spend_usd": round(spend, 2),
        "status": status,
        "report_ids": report_ids,
    }


def compute_secondary_evidence(
    req: dict[str, Any],
    data: DataStore,
    delivery_ids: list[str],
    as_of,
) -> dict[str, Any]:
    metric = req.get("secondary_metric")
    operator = req.get("secondary_operator") or "<="
    limit = to_float(req.get("secondary_limit_pct"), 0.0)

    num_sum = 0
    den_sum = 0
    confirmed = False
    pending = False
    partial = False
    unavailable = False
    report_ids: list[str] = []

    for did in delivery_ids:
        delivery = data.delivery_by_id.get(did)
        delivery_date = parse_date(delivery.get("delivery_date")) if delivery else None

        rows = [
            r for r in data.secondaries_by_delivery.get(did, [])
            if r.get("metric") == metric
        ]
        rep = latest_report(rows, as_of)
        if rep is None:
            unavailable = True
            continue

        report_ids.append(rep["report_id"])
        numerator = rep.get("numerator")
        denominator = rep.get("denominator")
        window_days = int(rep.get("window_days") or 0)
        settles_on = parse_date(rep.get("settles_on"))

        if numerator is None:
            if settles_on is not None and as_of is not None and settles_on > as_of:
                pending = True
            else:
                unavailable = True
            continue

        if denominator is None or int(denominator) <= 0:
            unavailable = True
            continue

        window_complete = True
        if delivery_date is not None and as_of is not None and window_days > 0:
            window_complete = delivery_date + timedelta(days=window_days) <= as_of
        if settles_on is not None and as_of is not None:
            window_complete = window_complete and settles_on <= as_of

        if window_complete:
            confirmed = True
            num_sum += int(numerator)
            den_sum += int(denominator)
        else:
            partial = True

    value = None
    meets_limit = None
    status = "unavailable"

    if confirmed and den_sum > 0 and not (pending or partial or unavailable):
        value = (num_sum / den_sum) * 100.0
        from decimal import Decimal
        lhs = Decimal(num_sum) * 100
        rhs = Decimal(str(limit)) * den_sum
        if operator == "<=":
            meets_limit = lhs <= rhs
        elif operator == ">=":
            meets_limit = lhs >= rhs
        else:
            meets_limit = None
        status = "confirmed"
    elif pending:
        status = "pending"
    elif partial:
        status = "partial_window"
    elif unavailable:
        status = "unavailable"
    else:
        status = "unavailable"

    return {
        "name": metric,
        "unit": "percent",
        "value": value,
        "status": status,
        "operator": operator,
        "limit": limit,
        "meets_limit": meets_limit,
        "numerator": num_sum if confirmed else None,
        "denominator": den_sum if confirmed else None,
        "report_ids": report_ids,
    }


def compute_primary_metric(
    req: dict[str, Any],
    outcome: dict[str, Any],
    spend: float,
) -> dict[str, Any]:
    objective = req.get("objective")
    success_event = req.get("success_event")
    outcome_value = req.get("outcome_value_usd")
    outcomes = outcome.get("qualifying_outcomes")
    status = outcome.get("status", "unavailable")

    if objective == "cost_per_outcome":
        name = "cost_per_outcome"
        unit = "USD"
        if status == "confirmed" and outcomes is not None and outcomes > 0 and spend > 0:
            value = round(spend / outcomes, 2)
            primary_status = "confirmed"
        elif status == "confirmed" and outcomes == 0:
            value = None
            primary_status = "unavailable"
        else:
            value = None
            primary_status = status
        return {
            "name": name,
            "unit": unit,
            "value": value,
            "status": primary_status,
            "success_event": success_event,
        }

    if objective == "max_confirmed_outcomes":
        name = "max_confirmed_outcomes"
        unit = "count"
        if status == "confirmed" and outcomes is not None:
            value = int(outcomes)
            primary_status = "confirmed"
        else:
            value = None
            primary_status = status
        return {
            "name": name,
            "unit": unit,
            "value": value,
            "status": primary_status,
            "success_event": success_event,
        }

    if objective == "net_value":
        name = "net_value"
        unit = "USD"
        if status == "confirmed" and outcomes is not None and outcome_value is not None:
            value = round((float(outcome_value) - to_float(req.get("incentive_cost_usd"))) * int(outcomes) - float(spend), 2)
            primary_status = "confirmed"
        else:
            value = None
            primary_status = status
        return {
            "name": name,
            "unit": unit,
            "value": value,
            "status": primary_status,
            "success_event": success_event,
            "outcome_value_usd": outcome_value,
        }

    return {
        "name": objective or "unknown",
        "unit": "unknown",
        "value": None,
        "status": "unavailable",
        "success_event": success_event,
    }


def get_ad_limit_cap(data: DataStore, ad_id: str, scope_id: str, as_of) -> tuple[float, str | None, str | None]:
    matching = []
    for limit in data.ad_limits:
        if limit.get("ad_id") != ad_id or limit.get("scope_id") != scope_id:
            continue
        effective = parse_date(limit.get("effective_on"))
        reported = parse_date(limit.get("reported_on"))
        if as_of is not None:
            if effective is not None and effective > as_of:
                continue
            if reported is not None and reported > as_of:
                continue
        matching.append(limit)

    if not matching:
        return math.inf, None, None

    def sort_key(row):
        return (
            parse_date(row.get("effective_on")) or parse_date("1970-01-01"),
            parse_date(row.get("reported_on")) or parse_date("1970-01-01"),
        )

    latest = max(matching, key=sort_key)
    max_spend = latest.get("max_spend_usd")
    remaining = latest.get("remaining_capacity")

    if max_spend is not None:
        cap = to_float(max_spend, 0.0)
    elif remaining is not None:
        cap = math.inf  # capacity is in outcomes, not dollars; converted in build_candidates
    else:
        cap = math.inf

    return cap, latest.get("limit_id"), latest.get("reason")


def build_candidates(req: dict[str, Any], data: DataStore, patterns: dict[str, Any]) -> list[dict[str, Any]]:
    case_id = req["case_id"]
    as_of = req.get("as_of_date")
    scopes = [s for s in data.scopes_by_case.get(case_id, []) if int(s.get("eligible") or 0) == 1]

    candidates: list[dict[str, Any]] = []

    for scope in scopes:
        scope_id = scope["scope_id"]
        deliveries = [
            d for d in data.deliveries_by_scope.get(scope_id, [])
            if parse_date(d.get("delivery_date")) is not None and parse_date(d.get("delivery_date")) <= as_of
        ]
        by_ad: dict[str, list[str]] = {}
        for d in deliveries:
            by_ad.setdefault(d["ad_id"], []).append(d["delivery_id"])

        for ad_id, delivery_ids in by_ad.items():
            ad_row = data.ads.get(ad_id)
            if not ad_row:
                continue
            if ad_row.get("ad_source") != "campaign" or ad_row.get("campaign_id") != req.get("campaign_id"):
                continue

            outcome = compute_outcome_evidence(req, data, delivery_ids, as_of)
            secondary = compute_secondary_evidence(req, data, delivery_ids, as_of)
            metric_req = req
            signed = patterns.get("signed_contributions", {}).get(ad_id)
            if signed is not None and req.get("objective") == "net_value" and not patterns.get("full_budget_alternative"):
                metric_req = dict(req, outcome_value_usd=signed)
                if "already reflect returns and offer credits" in req.get("question", "").lower():
                    metric_req["incentive_cost_usd"] = 0.0
            primary = compute_primary_metric(metric_req, outcome, outcome.get("spend_usd", 0.0))
            ad_limit_cap, ad_limit_id, ad_limit_reason = get_ad_limit_cap(data, ad_id, scope_id, as_of)

            placement_cue = patterns.get("placement_approval_cue")
            placement_ok = cue_matches(placement_cue, ad_row)
            # A separate safety audit cannot be replaced by the primary secondary metric.
            extra_audit = None
            if patterns.get("require_zero_live_mode_misroutes"):
                extra_audit = compute_secondary_evidence(
                    dict(req, secondary_metric="live_mode_misrouting_rate", secondary_operator="<=", secondary_limit_pct=0),
                    data, delivery_ids, as_of)
                placement_ok = placement_ok and extra_audit.get("status") == "confirmed" and extra_audit.get("meets_limit") is True
            limit_row = data.ad_limit_by_id.get(ad_limit_id, {})
            capacity = limit_row.get("remaining_capacity")
            if capacity is not None:
                if capacity <= 0:
                    ad_limit_cap = 0.0
                elif outcome.get("status") == "confirmed" and outcome.get("qualifying_outcomes") and outcome.get("spend_usd", 0) > 0:
                    ad_limit_cap = min(ad_limit_cap, capacity * outcome["spend_usd"] / outcome["qualifying_outcomes"])

            spend = outcome.get("spend_usd", 0.0)
            outcomes = outcome.get("qualifying_outcomes")

            score = None
            if primary.get("status") == "confirmed" and spend > 0:
                if req.get("objective") == "cost_per_outcome" and outcomes:
                    score = outcomes / spend
                elif req.get("objective") == "max_confirmed_outcomes" and outcomes is not None:
                    score = outcomes / spend
                elif req.get("objective") == "net_value" and primary.get("value") is not None:
                    score = primary.get("value") / spend

            candidate = {
                "ad_variant_id": ad_id,
                "scope": {"scope_id": scope_id},
                "scope_region": scope.get("region") or scope.get("country"),
                "scope_cap": to_float(scope.get("max_spend_usd"), 0.0),
                "ad_limit_cap": ad_limit_cap,
                "ad_limit_id": ad_limit_id,
                "ad_limit_reason": ad_limit_reason,
                "delivery_ids": delivery_ids,
                "spend_usd": spend,
                "qualifying_outcomes": outcomes,
                "primary": primary,
                "secondary": secondary,
                "score": score,
                "placement_ok": placement_ok,
                "placement_cue": placement_cue,
                "outcome_report_ids": outcome.get("report_ids", []),
                "secondary_report_ids": secondary.get("report_ids", []) + (extra_audit.get("report_ids", []) if extra_audit else []),
                "extra_audit": extra_audit,
                "outcome_status": outcome.get("status"),
                "ad_row": ad_row,
                "scope_row": scope,
            }
            candidates.append(candidate)

    return candidates


def is_normal_fundable(cand: dict[str, Any], req: dict[str, Any]) -> bool:
    if cand.get("scope_cap", 0) <= 0:
        return False
    if not cand.get("placement_ok", True):
        return False
    if cand.get("primary", {}).get("status") != "confirmed":
        return False
    if cand.get("secondary", {}).get("status") != "confirmed" and not (cand.get("secondary", {}).get("status") == "projected" and cand.get("audit_bound", {}).get("authorized") is True):
        return False
    if cand.get("secondary", {}).get("meets_limit") is not True:
        return False
    if cand.get("spend_usd", 0) <= 0:
        return False

    objective = req.get("objective")
    outcomes = cand.get("qualifying_outcomes")
    primary_value = cand.get("primary", {}).get("value")

    if objective == "cost_per_outcome":
        return outcomes is not None and outcomes > 0 and primary_value is not None
    if objective == "max_confirmed_outcomes":
        return outcomes is not None and outcomes > 0
    if objective == "net_value":
        return primary_value is not None and primary_value > 0
    return False