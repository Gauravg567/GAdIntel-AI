from __future__ import annotations

import csv
import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

from .config import DB_PATHS, SCORED_REQUESTS_CSV, BRIEFS_DIR


def parse_date(value: Any) -> date | None:
    if value is None or value == "":
        return None
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if not text:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        try:
            return datetime.fromisoformat(text).date()
        except ValueError:
            return None


def to_float(value: Any, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def to_int(value: Any, default: int | None = None) -> int | None:
    if value is None or value == "":
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return default


@dataclass
class DataStore:
    ads: dict[str, dict[str, Any]] = field(default_factory=dict)
    scopes_by_case: dict[str, list[dict[str, Any]]] = field(default_factory=lambda: defaultdict(list))
    scope_by_id: dict[str, dict[str, Any]] = field(default_factory=dict)
    deliveries_by_scope: dict[str, list[dict[str, Any]]] = field(default_factory=lambda: defaultdict(list))
    delivery_by_id: dict[str, dict[str, Any]] = field(default_factory=dict)
    outcomes_by_delivery: dict[str, list[dict[str, Any]]] = field(default_factory=lambda: defaultdict(list))
    outcome_by_id: dict[str, dict[str, Any]] = field(default_factory=dict)
    secondaries_by_delivery: dict[str, list[dict[str, Any]]] = field(default_factory=lambda: defaultdict(list))
    secondary_by_id: dict[str, dict[str, Any]] = field(default_factory=dict)
    ad_limits: list[dict[str, Any]] = field(default_factory=list)
    ad_limit_by_id: dict[str, dict[str, Any]] = field(default_factory=dict)
    ab_tests: list[dict[str, Any]] = field(default_factory=list)
    ab_tests_by_comparison: dict[str, list[dict[str, Any]]] = field(default_factory=lambda: defaultdict(list))
    segments_by_delivery: dict[str, list[dict[str, Any]]] = field(default_factory=lambda: defaultdict(list))
    segment_by_id: dict[str, dict[str, Any]] = field(default_factory=dict)
    briefs_by_campaign: dict[str, dict[str, str]] = field(default_factory=dict)


def _load_sqlite_table(db_path: Path, table_name: str) -> list[dict[str, Any]]:
    if not db_path.exists():
        return []
    conn = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(f"SELECT * FROM {table_name}").fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def load_scored_requests() -> list[dict[str, Any]]:
    with SCORED_REQUESTS_CSV.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        requests = []
        for row in reader:
            row["budget_usd"] = to_float(row.get("budget_usd"), 0.0)
            row["outcome_value_usd"] = to_float(row.get("outcome_value_usd"), 0.0) if row.get("outcome_value_usd") not in (None, "") else None
            row["incentive_cost_usd"] = to_float(row.get("incentive_cost_usd"), 0.0) if row.get("incentive_cost_usd") not in (None, "") else None
            row["secondary_limit_pct"] = to_float(row.get("secondary_limit_pct"), 0.0)
            row["as_of_date"] = parse_date(row.get("as_of"))
            row["decision_deadline_date"] = parse_date(row.get("decision_deadline"))
            requests.append(row)
        return requests


def load_data() -> DataStore:
    data = DataStore()

    ads_rows = _load_sqlite_table(DB_PATHS["ads"], "ads")
    for row in ads_rows:
        data.ads[row["ad_id"]] = row

    scope_rows = _load_sqlite_table(DB_PATHS["case_scopes"], "case_scopes")
    for row in scope_rows:
        data.scope_by_id[row["scope_id"]] = row
        if row.get("case_id"):
            data.scopes_by_case[row["case_id"]].append(row)

    delivery_rows = _load_sqlite_table(DB_PATHS["delivery_report"], "delivery_report")
    for row in delivery_rows:
        data.delivery_by_id[row["delivery_id"]] = row
        data.deliveries_by_scope[row["scope_id"]].append(row)

    outcome_rows = _load_sqlite_table(DB_PATHS["outcome_reports"], "outcome_reports")
    for row in outcome_rows:
        data.outcome_by_id[row["report_id"]] = row
        data.outcomes_by_delivery[row["delivery_id"]].append(row)

    secondary_rows = _load_sqlite_table(DB_PATHS["secondary_reports"], "secondary_reports")
    for row in secondary_rows:
        data.secondary_by_id[row["report_id"]] = row
        data.secondaries_by_delivery[row["delivery_id"]].append(row)

    limit_rows = _load_sqlite_table(DB_PATHS["ad_limits"], "ad_limits")
    for row in limit_rows:
        data.ad_limits.append(row)
        data.ad_limit_by_id[row["limit_id"]] = row

    ab_rows = _load_sqlite_table(DB_PATHS["ab_tests"], "ab_tests")
    for row in ab_rows:
        data.ab_tests.append(row)
        data.ab_tests_by_comparison[row["comparison_id"]].append(row)

    segment_rows = _load_sqlite_table(DB_PATHS["video_segment_metrics"], "video_segment_metrics")
    for row in segment_rows:
        data.segment_by_id[row["segment_report_id"]] = row
        data.segments_by_delivery[row["delivery_id"]].append(row)

    for path in sorted(BRIEFS_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8-sig")
        match = re.search(r"\*\*Campaign ID\*\*\s*`([^`]+)`", text)
        if match:
            data.briefs_by_campaign[match.group(1)] = {"file": path.name, "text": text}
    return data