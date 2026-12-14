from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Any

MONTH_MAP = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}


def lower(text: Any) -> str:
    return str(text or "").lower()


def parse_patterns(question: str, as_of: date | None, budget: float) -> dict[str, Any]:
    q = str(question or "")
    ql = lower(q)

    patterns: dict[str, Any] = {
        "raw_question": q,
        "full_budget_alternative": "full-budget alternatives" in ql or "full budget alternatives" in ql,
        "fixed_block": "book at most one complete block" in ql or "no partial blocks" in ql,
        "shared_cap": parse_shared_cap(q, as_of),
        "signed_contributions": parse_signed_contributions(q),
        "placement_approval_cue": parse_placement_approval(q),
        "peer_request": bool(re.search(r"can we use .* to set an engagement target", ql)) or "peer creative" in ql,
        "should_propose_test": any(
            marker in ql
            for marker in [
                "propose",
                "test",
                "a/b",
                "experiment",
                "draft creative question",
                "assess a separate test slot",
                "can the team apply the proposed creative edit",
                "recommend a follow-up creative test",
                "what should happen to the test",
            ]
        ),
        "draft_question": parse_draft_question(q),
        "test_cost": parse_test_cost(q),
        "result_deadline": parse_result_deadline(q, as_of),
        "require_zero_live_mode_misroutes": "zero live-mode misroutes" in ql or "zero live mode misroutes" in ql,
        "worst_case_audit": parse_worst_case_audit(q),
        "audit_floor_text": parse_audit_floor(q),
    }

    return patterns


def parse_shared_cap(question: str, as_of: date | None) -> dict[str, Any] | None:
    ql = lower(question)
    if "shared cap covers" not in ql:
        return None

    ads = re.findall(r"ad_\d+", question)
    if not ads:
        return None

    cap_matches = re.findall(
        r"published and effective on (\d{4}-\d{2}-\d{2}) (?:was|is) \$([0-9.]+)",
        question,
        re.IGNORECASE,
    )
    if not cap_matches:
        return None

    caps = []
    for date_text, amount_text in cap_matches:
        try:
            effective = date.fromisoformat(date_text)
            amount = float(amount_text)
            caps.append((effective, amount))
        except ValueError:
            continue

    if not caps:
        return None

    if as_of is not None:
        eligible = [cap for cap in caps if cap[0] <= as_of]
        if eligible:
            effective, amount = max(eligible, key=lambda x: x[0])
        else:
            return None  # no published cap was active at cutoff
    else:
        effective, amount = max(caps, key=lambda x: x[0])

    return {
        "ads": set(ads),
        "amount": amount,
        "effective_on": effective.isoformat(),
    }


def parse_signed_contributions(question: str) -> dict[str, float]:
    matches = re.findall(
        r"\$([0-9.]+)(?:\s+per\s+qualifying\s+(?:unit|order))?\s+for\s+(ad_\d+)",
        question,
        re.IGNORECASE,
    )
    result: dict[str, float] = {}
    for amount_text, ad_id in matches:
        try:
            result[ad_id] = float(amount_text)
        except ValueError:
            continue
    return result


def parse_placement_approval(question: str) -> str | None:
    m = re.search(r"Placement approval requires the shipped creative to use (.+?)\.", question, re.IGNORECASE | re.DOTALL)
    if not m:
        return None
    return m.group(1).strip()


def parse_draft_question(question: str) -> str | None:
    m = re.search(r"draft creative question is\s*[‘'\"](.*?)[’'\"]", question, re.IGNORECASE | re.DOTALL)
    if m:
        return m.group(1).strip()
    m = re.search(r"The draft creative question is\s*(.+?)\.", question, re.IGNORECASE | re.DOTALL)
    if m:
        return m.group(1).strip()
    return None


def parse_test_cost(question: str) -> dict[str, Any]:
    per_arm = None
    setup_fee = None

    m = re.search(r"\$([0-9.]+)\s+of media\s+for each arm", question, re.IGNORECASE)
    if m:
        per_arm = float(m.group(1))
    else:
        m = re.search(r"at least \$([0-9.]+)\s+of media per arm", question, re.IGNORECASE)
        if m:
            per_arm = float(m.group(1))
        else:
            m = re.search(r"\$([0-9.]+)\s+of media per arm", question, re.IGNORECASE)
            if m:
                per_arm = float(m.group(1))

    if per_arm is None:
        m = re.search(r"\$([0-9]+(?:\.[0-9]+)?)(?:[- ]+per[- ]+arm|\s+for each arm)", question, re.IGNORECASE)
        if m:
            per_arm = float(m.group(1))
    m = re.search(r"one-time \$([0-9.]+)\s+setup fee", question, re.IGNORECASE)
    if m:
        setup_fee = float(m.group(1))

    if per_arm is None and setup_fee is None:
        return {}

    estimated = 0.0
    if per_arm is not None:
        estimated += 2 * per_arm
    if setup_fee is not None:
        estimated += setup_fee

    return {
        "per_arm_usd": per_arm,
        "setup_fee_usd": setup_fee,
        "estimated_cost_usd": round(estimated, 2),
    }


def parse_result_deadline(question: str, as_of: date | None) -> date | None:
    m = re.search(r"by\s+([A-Za-z]+)\s+(\d{1,2})", question)
    if not m:
        return None
    month_name = m.group(1).lower()
    day = int(m.group(2))
    month = MONTH_MAP.get(month_name)
    if month is None or as_of is None:
        return None
    year = as_of.year
    try:
        parsed = date(year, month, day)
    except ValueError:
        return None
    if parsed < as_of:
        try:
            parsed = date(year + 1, month, day)
        except ValueError:
            return None
    return parsed


def parse_worst_case_audit(question: str) -> dict[str, Any] | None:
    m = re.search(
        r"fixed (\d+)-checkout cohort:\s*(\d+)\s*have been adjudicated and\s*(\d+)\s*are unresolved",
        question,
        re.IGNORECASE,
    )
    if not m:
        return None
    cohort = int(m.group(1))
    adjudicated = int(m.group(2))
    unresolved = int(m.group(3))

    m2 = re.search(r"records\s*(\d+)\s*misroutes", question, re.IGNORECASE)
    adjudicated_misroutes = int(m2.group(1)) if m2 else None

    return {
        "cohort": cohort,
        "adjudicated": adjudicated,
        "unresolved": unresolved,
        "adjudicated_misroutes": adjudicated_misroutes,
    }


def parse_audit_floor(question: str) -> dict[str, Any] | None:
    m = re.search(r"audited rate must be at least ([0-9.]+)%", question, re.IGNORECASE)
    if not m:
        return None
    return {"floor_pct": float(m.group(1))}


def format_ms(ms: int | float) -> str:
    total_seconds = float(ms) / 1000.0
    minutes = int(total_seconds // 60)
    seconds = total_seconds - minutes * 60
    return f"{minutes:02d}:{seconds:04.1f}"


def cue_matches(cue: str | None, ad_row: dict[str, Any]) -> bool:
    if not cue:
        return True
    text = " ".join(
        str(ad_row.get(key, ""))
        for key in ["ad_copy", "cta", "media_path", "brand"]
    ).lower()
    tokens = [tok for tok in re.split(r"[^a-zA-Z0-9]+", lower(cue)) if len(tok) >= 4]
    if not tokens:
        return True
    return any(tok in text for tok in tokens)