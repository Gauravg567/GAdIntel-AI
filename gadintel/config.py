from __future__ import annotations

import os
from pathlib import Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


ROOT = _repo_root()
DATASET_ROOT = ROOT / "dataset"
CODE_ROOT = ROOT / "code"
EVAL_DIR = CODE_ROOT / "evaluation"

# Scored campaign-agent traces must remain inside code/evaluation/traces/
# so they are packaged inside code.zip.
TRACE_DIR = EVAL_DIR / "traces"

BRIEFS_DIR = DATASET_ROOT / "campaign_briefs"
MEDIA_DIR = DATASET_ROOT / "media"


def _env_path(name: str, default: Path) -> Path:
    value = os.getenv(name)
    if value is None or str(value).strip() == "":
        return default.resolve()

    p = Path(str(value).strip())
    if not p.is_absolute():
        p = ROOT / p

    return p.resolve()


# ---------------------------------------------------------------------
# Primary runtime paths
# ---------------------------------------------------------------------

REQUESTS_CSV = _env_path(
    "GADINTEL_REQUESTS",
    DATASET_ROOT / "marketing_requests.csv",
)

OUTPUT_CSV = _env_path(
    "GADINTEL_OUTPUT",
    ROOT / "output.csv",
)

SCORED_TRACE_PATH = _env_path(
    "GADINTEL_TRACE",
    TRACE_DIR / "scored_agent_trace.jsonl",
)

USAGE_REPORT = _env_path(
    "GADINTEL_USAGE_REPORT",
    EVAL_DIR / "usage_report.md",
)

EVALUATION_MD_PATH = _env_path(
    "GADINTEL_EVALUATION_MD",
    EVAL_DIR / "evaluation.md",
)


# ---------------------------------------------------------------------
# Backward-compatible aliases for existing Phase 3A modules
# ---------------------------------------------------------------------

# Older code may import any of these names.
SCORED_REQUESTS_CSV = REQUESTS_CSV
MARKETING_REQUESTS_CSV = REQUESTS_CSV
REQUEST_CSV = REQUESTS_CSV

OUTPUT_PATH = OUTPUT_CSV
SUBMISSION_CSV = OUTPUT_CSV

AGENT_TRACE_PATH = SCORED_TRACE_PATH
SCORED_AGENT_TRACE_PATH = SCORED_TRACE_PATH
TRACE_PATH = SCORED_TRACE_PATH

USAGE_REPORT_MD_PATH = USAGE_REPORT
USAGE_REPORT_PATH = USAGE_REPORT

# Older code may expect DB_PATHS or SQLITE_PATHS.
DB_PATHS = {
    "ads": DATASET_ROOT / "ads.sqlite",
    "case_scopes": DATASET_ROOT / "case_scopes.sqlite",
    "delivery_report": DATASET_ROOT / "delivery_report.sqlite",
    "outcome_reports": DATASET_ROOT / "outcome_reports.sqlite",
    "secondary_reports": DATASET_ROOT / "secondary_reports.sqlite",
    "ad_limits": DATASET_ROOT / "ad_limits.sqlite",
    "ab_tests": DATASET_ROOT / "ab_tests.sqlite",
    "video_segment_metrics": DATASET_ROOT / "video_segment_metrics.sqlite",
}

SQLITE_PATHS = DB_PATHS


# ---------------------------------------------------------------------
# Sample / regression paths
# ---------------------------------------------------------------------

SAMPLE_REQUESTS_CSV = DATASET_ROOT / "sample_marketing_requests.csv"
SAMPLE_OUTPUT_CSV = DATASET_ROOT / "sample_output.csv"

GENERATED_SAMPLE_OUTPUT_CSV = _env_path(
    "GADINTEL_GENERATED_SAMPLE_OUTPUT",
    ROOT / "sample_output_generated.csv",
)

# Sample trace is development-facing by default. Keep the scored trace inside
# code/evaluation/traces/ for submission packaging.
SAMPLE_TRACE_PATH = _env_path(
    "GADINTEL_SAMPLE_TRACE",
    ROOT / "sample_agent_trace.jsonl",
)

SAMPLE_USAGE_REPORT = _env_path(
    "GADINTEL_SAMPLE_USAGE_REPORT",
    ROOT / "sample_usage_report.md",
)

SAMPLE_REGRESSION_REPORT = EVAL_DIR / "sample_decision_regression.md"


def ensure_runtime_dirs() -> None:
    """
    Create directories needed by the agent, evaluator, and trace writer.

    This is intentionally explicit instead of happening at import time so
    importing config.py remains side-effect-light.
    """
    for path in (
        EVAL_DIR,
        TRACE_DIR,
        OUTPUT_CSV.parent,
        SCORED_TRACE_PATH.parent,
        USAGE_REPORT.parent,
        EVALUATION_MD_PATH.parent,
        GENERATED_SAMPLE_OUTPUT_CSV.parent,
        SAMPLE_TRACE_PATH.parent,
        SAMPLE_USAGE_REPORT.parent,
        SAMPLE_REGRESSION_REPORT.parent,
    ):
        path.mkdir(parents=True, exist_ok=True)