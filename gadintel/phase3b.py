from __future__ import annotations

import csv
import json
import os
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .ai import AI_CLIENT, USAGE, require_ai, require_vision_success, write_usage_report
from .config import (
    DB_PATHS,
    OUTPUT_CSV,
    REQUESTS_CSV,
    SCORED_TRACE_PATH,
    USAGE_REPORT,
    ensure_runtime_dirs,
)
from .media import (
    IMAGE_EXTS,
    VIDEO_EXTS,
    MediaInspection,
    get_media_images,
    inspect_ad_media,
    inspect_media_with_ai,
)


TRUTHY = {"1", "true", "yes", "on", "y"}

FIELDNAMES = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

APPROVAL_TRIGGERS = [
    "placement approval requires",
    "approval requires",
    "production rule",
    "signed placement note",
    "signed creative",
    "signed conditions",
    "current handoff",
    "trafficking note",
    "inventory note",
    "clearance",
    "must be displayed",
    "must retain",
    "should stay",
    "keep visible",
    "what must survive",
    "match the current",
    "match the delivered",
    "check the actual",
    "check the signed",
]

VISUAL_TERMS = {
    "image",
    "video",
    "frame",
    "visual",
    "visible",
    "storefront",
    "on-screen",
    "on screen",
    "displayed",
    "shown",
    "crop",
    "artwork",
    "render",
    "thumbnail",
    "product still",
    "scene",
    "footage",
    "clip",
    "cut",
    "close-up",
    "close up",
    "creative",
    "asset",
}

STRICT_VISUAL_TERMS = {
    "address",
    "storefront",
    "visible",
    "displayed",
    "shown",
    "on-screen",
    "on screen",
    "crop",
    "artwork",
    "render",
    "thumbnail",
    "product still",
    "scene",
    "close-up",
    "close up",
    "footage",
    "what viewers actually saw",
    "actually ran",
    "actually shown",
    "actually visible",
}

COPY_TERMS = {
    "copy",
    "caption",
    "headline",
    "line",
    "wording",
    "message",
    "cta",
    "button",
    "text",
    "sentence",
    "phrase",
    "call to action",
}

CREATIVE_TRIGGER_TERMS = {
    "creative",
    "test",
    "a/b",
    "ab",
    "opening",
    "copy",
    "image",
    "video",
    "which product",
    "what should",
    "keep visible",
    "remain",
    "edit",
    "new creative",
    "brief",
    "propose",
    "recommend",
    "timestamp",
    "storefront",
    "artwork",
    "crop",
    "explainer",
    "message",
    "caption",
    "button",
    "cta",
    "inspect",
    "visible",
    "footage",
    "clip",
    "still",
    "scene",
}

STOPWORDS = {
    "about",
    "after",
    "against",
    "all",
    "also",
    "and",
    "any",
    "are",
    "as",
    "at",
    "be",
    "been",
    "before",
    "being",
    "between",
    "both",
    "but",
    "by",
    "can",
    "cannot",
    "could",
    "did",
    "do",
    "does",
    "doing",
    "done",
    "down",
    "during",
    "each",
    "for",
    "from",
    "had",
    "has",
    "have",
    "having",
    "her",
    "here",
    "him",
    "his",
    "how",
    "i",
    "if",
    "in",
    "into",
    "is",
    "it",
    "its",
    "just",
    "like",
    "may",
    "me",
    "more",
    "most",
    "must",
    "my",
    "no",
    "nor",
    "not",
    "now",
    "of",
    "off",
    "on",
    "one",
    "only",
    "or",
    "other",
    "our",
    "out",
    "over",
    "own",
    "same",
    "she",
    "should",
    "so",
    "some",
    "such",
    "than",
    "that",
    "the",
    "their",
    "them",
    "then",
    "there",
    "these",
    "they",
    "this",
    "those",
    "through",
    "to",
    "too",
    "under",
    "until",
    "up",
    "us",
    "use",
    "used",
    "uses",
    "using",
    "was",
    "we",
    "were",
    "what",
    "when",
    "where",
    "which",
    "while",
    "who",
    "whom",
    "why",
    "will",
    "with",
    "would",
    "you",
    "your",
    "approval",
    "requires",
    "require",
    "placement",
    "creative",
    "shipped",
    "signed",
    "note",
    "handoff",
    "rule",
    "condition",
    "conditions",
    "current",
    "latest",
    "actual",
    "already",
    "still",
    "must",
    "need",
    "needs",
    "want",
    "wants",
    "ask",
    "asks",
    "said",
    "says",
    "can",
    "could",
    "should",
    "would",
    "may",
    "might",
    "will",
    "shall",
}

_VISUAL_CLAIM_RE = re.compile(
    r"""
    (
        visual\ inspection
        | visually\ inspected
        | image\ shows
        | video\ shows
        | frame\ shows
        | asset\ shows
        | storefront\ shows
        | artwork\ shows
        | crop\ shows
        | on-screen\ (?:text|line|wording)
        | on\ screen\ (?:text|line|wording)
        | visible\ in\ the\ (?:image|video|creative|asset)
        | the\ (?:image|video|frame|asset|creative)\ shows
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

_TIMESTAMP_RE = re.compile(r"\b\d{2}:\d{2}\b")


def _env_flag(name: str, default: str = "0") -> bool:
    return os.getenv(name, default).strip().lower() in TRUTHY


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)).strip())
    except Exception:
        return default


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def append_trace_event(event: dict[str, Any]) -> None:
    """
    Append one JSONL event to the scored campaign-agent trace.

    The default path is code/evaluation/traces/scored_agent_trace.jsonl.
    """
    path = Path(SCORED_TRACE_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)

    enriched = {
        "timestamp_utc": _utc_now(),
        **event,
    }

    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(enriched, ensure_ascii=False, separators=(",", ":")) + "\n")


def trace_media_inspection(
    case_id: str,
    ad_id: str,
    inspection: MediaInspection,
    purpose: str,
    cached: bool = False,
) -> None:
    append_trace_event(
        {
            "event": "ai_media_inspection",
            "case_id": case_id,
            "ad_variant_id": ad_id,
            "purpose": purpose,
            "cached": cached,
            "status": inspection.status,
            "visual_inspection": bool(inspection.visual_inspection),
            "model": inspection.model,
            "provider": inspection.provider,
            "images_sent": int(inspection.images_sent),
            "frames_extracted": int(inspection.frames_extracted),
            "fallback": bool(inspection.fallback),
            "error": inspection.error,
            "media_path": inspection.media_path,
            "media_kind": inspection.media_kind,
        }
    )


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES, quoting=csv.QUOTE_MINIMAL)
        writer.writeheader()

        for row in rows:
            writer.writerow({key: row.get(key, "") for key in FIELDNAMES})


def _load_json_array(value: Any, field_name: str, case_id: str) -> list[Any]:
    if value is None:
        return []

    text = str(value).strip()
    if not text:
        return []

    try:
        parsed = json.loads(text)
    except Exception as exc:
        raise ValueError(f"{case_id}: {field_name} is not valid JSON: {exc}") from exc

    if not isinstance(parsed, list):
        raise ValueError(f"{case_id}: {field_name} must be a JSON array")

    return parsed


def _dump_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _normalize_text(value: Any) -> str:
    text = str(value or "").lower()
    text = text.replace("\u2013", "-")
    text = text.replace("\u2014", "-")
    text = text.replace("\u2018", "'")
    text = text.replace("\u2019", "'")
    text = text.replace("\u201c", '"')
    text = text.replace("\u201d", '"')
    text = re.sub(r"[/\\_\-]+", " ", text)
    text = re.sub(r"[^a-z0-9\s'\"&%.,:;()+/-]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _split_sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", str(text or "")) if part.strip()]


def _extract_quoted_phrases(text: str) -> list[str]:
    phrases: list[str] = []

    patterns = [
        r'"([^"]{3,160})"',
        r"\u201c([^\u201d]{3,160})\u201d",
        r"\u2018([^\u2019]{3,160})\u2019",
    ]

    for pattern in patterns:
        for match in re.finditer(pattern, str(text or "")):
            phrase = _normalize_text(match.group(1))
            if phrase:
                phrases.append(phrase)

    # Deduplicate while preserving order.
    return list(dict.fromkeys(phrases))


def _keywords_from_text(text: str) -> list[str]:
    norm = _normalize_text(text)
    tokens = re.findall(r"[a-z0-9]+", norm)
    keywords = [token for token in tokens if len(token) >= 4 and token not in STOPWORDS]
    return list(dict.fromkeys(keywords))


@dataclass
class ApprovalRequirement:
    raw: str
    phrases: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    requires_visual: bool = False
    requires_strict_visual: bool = False
    requires_copy: bool = False
    media_type: str | None = None
    confidence: str = "low"


@dataclass
class ApprovalResult:
    satisfied: bool
    basis: str
    reasons: list[str] = field(default_factory=list)
    requires_visual: bool = False
    requires_strict_visual: bool = False
    visual_evidence_ok: bool = False
    confidence: str = "low"


def parse_approval_requirement(question: str) -> ApprovalRequirement:
    text = str(question or "")
    sentences = _split_sentences(text)

    parts: list[str] = []

    for sentence in sentences:
        norm = _normalize_text(sentence)
        if any(trigger in norm for trigger in APPROVAL_TRIGGERS):
            parts.append(sentence.strip())

    raw = " ".join(parts).strip()
    if not raw:
        return ApprovalRequirement(raw="")

    norm_raw = _normalize_text(raw)

    phrases = _extract_quoted_phrases(raw)

    # Also capture quoted phrases from the full question if they appear in
    # a sentence that contains an approval trigger.
    for sentence in sentences:
        if any(trigger in _normalize_text(sentence) for trigger in APPROVAL_TRIGGERS):
            for phrase in _extract_quoted_phrases(sentence):
                if phrase not in phrases:
                    phrases.append(phrase)

    keywords = _keywords_from_text(raw)

    requires_visual = any(term in norm_raw for term in VISUAL_TERMS)
    requires_strict_visual = any(term in norm_raw for term in STRICT_VISUAL_TERMS)
    requires_copy = any(term in norm_raw for term in COPY_TERMS)

    media_type = None
    if any(term in norm_raw for term in {"video", "footage", "clip", "cut"}):
        media_type = "video"
    elif any(term in norm_raw for term in {"image", "still", "photo", "artwork", "thumbnail"}):
        media_type = "image"

    if "placement approval requires" in norm_raw or "approval requires" in norm_raw:
        confidence = "high"
    elif any(trigger in norm_raw for trigger in APPROVAL_TRIGGERS):
        confidence = "medium"
    else:
        confidence = "low"

    return ApprovalRequirement(
        raw=raw,
        phrases=phrases,
        keywords=keywords,
        requires_visual=requires_visual,
        requires_strict_visual=requires_strict_visual,
        requires_copy=requires_copy,
        media_type=media_type,
        confidence=confidence,
    )


def _media_kind(ad: dict[str, Any]) -> str:
    path = str(ad.get("media_path") or "").lower()
    suffix = Path(path).suffix

    if suffix in VIDEO_EXTS:
        return "video"
    if suffix in IMAGE_EXTS:
        return "image"
    return "none"


def _ad_blob(ad: dict[str, Any]) -> str:
    parts = [
        ad.get("ad_id"),
        ad.get("campaign_id"),
        ad.get("brand"),
        ad.get("ad_source"),
        ad.get("ad_copy"),
        ad.get("cta"),
        ad.get("media_path"),
        Path(str(ad.get("media_path") or "")).stem,
    ]
    return _normalize_text(" ".join(str(p or "") for p in parts))


def _flatten_inspection_text(data: dict[str, Any]) -> str:
    if not isinstance(data, dict):
        return ""

    texts: list[str] = []

    def add_value(value: Any) -> None:
        if value is None:
            return

        if isinstance(value, str):
            texts.append(value)
            return

        if isinstance(value, (int, float, bool)):
            texts.append(str(value))
            return

        if isinstance(value, list):
            for item in value:
                add_value(item)
            return

        if isinstance(value, dict):
            for item in value.values():
                add_value(item)
            return

    for key in (
        "visible_text",
        "on_screen_text",
        "scene_description",
        "visual_summary",
        "detected_products",
        "detected_locations",
        "address_or_location",
        "notes",
        "compliance_notes",
        "matched_terms",
    ):
        add_value(data.get(key))

    return _normalize_text(" ".join(texts))


def _build_approval_prompt(requirement: ApprovalRequirement, ad: dict[str, Any]) -> str:
    return (
        "Inspect the supplied creative for a placement approval check.\n\n"
        f"Approval requirement: {requirement.raw}\n\n"
        f"Ad ID: {ad.get('ad_id') or ad.get('ad_variant_id') or ''}\n"
        f"Campaign ID: {ad.get('campaign_id') or ''}\n"
        f"Brand: {ad.get('brand') or ''}\n"
        f"Ad source: {ad.get('ad_source') or ''}\n"
        f"Ad copy: {ad.get('ad_copy') or ''}\n"
        f"CTA: {ad.get('cta') or ''}\n"
        f"Media path: {ad.get('media_path') or ''}\n\n"
        "Rules:\n"
        "- Use only visible media content and supplied metadata.\n"
        "- Do not infer unseen text or scenes.\n"
        "- If the requirement asks for an address, storefront, crop, artwork, on-screen wording, or visible detail, report only what is visible.\n"
        "- matches_requirement may be true only when the visible creative or supplied copy/CTA supports the requirement.\n"
        "- matched_terms must contain concrete terms from the requirement that are actually evidenced.\n\n"
        "Return JSON only with these fields:\n"
        "visible_text, on_screen_text, scene_description, detected_products, "
        "detected_locations, address_or_location, matches_requirement, "
        "matched_terms, missing_terms, notes."
    )

_GENERIC_VISUAL_PROMPT_VERSION = "v1"
_VISUAL_EVIDENCE_CACHE: dict[str, MediaInspection | None] = {}
def _build_creative_inspection_prompt(question: str, ad: dict[str, Any]) -> str:
    return (
        "Inspect the supplied creative for a campaign recommendation.\n\n"
        f"Client question: {question}\n\n"
        f"Ad ID: {ad.get('ad_id') or ad.get('ad_variant_id') or ''}\n"
        f"Brand: {ad.get('brand') or ''}\n"
        f"Ad copy: {ad.get('ad_copy') or ''}\n"
        f"CTA: {ad.get('cta') or ''}\n"
        f"Media path: {ad.get('media_path') or ''}\n\n"
        "Rules:\n"
        "- Report only visible content and supplied metadata.\n"
        "- Do not invent timestamps. Timestamps may come only from supplied video segment metrics, not visual guessing.\n"
        "- Do not claim a visual inspection unless visual media was successfully inspected.\n\n"
        "Return JSON only with these fields:\n"
        "visible_text, on_screen_text, scene_description, visual_summary, "
        "detected_products, detected_locations, notable_creative_elements, notes."
    )

def _generic_visual_prompt(ad: dict[str, Any]) -> str:
    return (
        "Inspect the supplied creative and report only visible facts.\n\n"
        f"Ad ID: {ad.get('ad_id') or ad.get('ad_variant_id') or ''}\n"
        f"Brand: {ad.get('brand') or ''}\n"
        f"Ad source: {ad.get('ad_source') or ''}\n"
        f"Ad copy: {ad.get('ad_copy') or ''}\n"
        f"CTA: {ad.get('cta') or ''}\n"
        f"Media path: {ad.get('media_path') or ''}\n\n"
        "Rules:\n"
        "- Report only visible content and supplied metadata.\n"
        "- Do not infer unseen text or scenes.\n"
        "- Do not invent timestamps.\n"
        "- If no visual media is available, say so in notes and do not claim visual inspection.\n\n"
        "Return JSON only with these fields:\n"
        "visible_text, on_screen_text, scene_description, visual_summary, "
        "detected_products, detected_locations, address_or_location, "
        "notable_creative_elements, notes."
    )


def _get_cached_visual_inspection(
    case_id: str,
    ad_id: str,
    ad: dict[str, Any],
    purpose: str,
    required: bool = False,
) -> MediaInspection | None:
    """
    Reusable visual evidence cache.
    """
    media_path = str(ad.get("media_path") or "")
    key = f"{ad_id}|{media_path}|{_GENERIC_VISUAL_PROMPT_VERSION}"

    if key in _VISUAL_EVIDENCE_CACHE:
        cached = _VISUAL_EVIDENCE_CACHE[key]
        if cached is not None:
            trace_media_inspection(case_id, ad_id, cached, purpose, cached=True)
            append_trace_event(
                {
                    "event": "visual_evidence_cache_hit",
                    "case_id": case_id,
                    "ad_variant_id": ad_id,
                    "purpose": purpose,
                    "status": cached.status,
                    "visual_inspection": bool(cached.visual_inspection),
                    "model": cached.model,
                    "provider": cached.provider,
                    "media_path": cached.media_path,
                    "media_kind": cached.media_kind,
                }
            )
        return cached

    if _media_kind(ad) == "none":
        _VISUAL_EVIDENCE_CACHE[key] = None
        return None

    images = get_media_images(ad)
    if not images:
        _VISUAL_EVIDENCE_CACHE[key] = None
        return None

    prompt = _generic_visual_prompt(ad)
    cache_hits_before = USAGE.cache_hits
    inspection = inspect_ad_media(
        ad=ad,
        user_prompt=prompt,
        images=images,
        require_visual=required,
        allow_text_fallback=not required,
        purpose=purpose,
    )

    trace_media_inspection(case_id, ad_id, inspection, purpose=purpose, cached=USAGE.cache_hits > cache_hits_before)

    if inspection.status == "success" and inspection.visual_inspection:
        _VISUAL_EVIDENCE_CACHE[key] = inspection
    return inspection


def evaluate_placement_approval(
    requirement: ApprovalRequirement,
    ad: dict[str, Any],
    inspection: MediaInspection | None = None,
) -> ApprovalResult:
    if not requirement.raw:
        return ApprovalResult(
            satisfied=True,
            basis="no-explicit-requirement",
            reasons=[],
            confidence=requirement.confidence,
        )

    blob = _ad_blob(ad)
    visible = _flatten_inspection_text(inspection.data if inspection else {})
    combined = _normalize_text(f"{blob} {visible}")

    reasons: list[str] = []
    missing: list[str] = []

    # 1. Quoted phrases must be evidenced.
    for phrase in requirement.phrases:
        if phrase and phrase not in combined:
            missing.append(f"quoted phrase: {phrase}")

    # 2. Required media type.
    if requirement.media_type:
        kind = _media_kind(ad)
        if requirement.media_type == "video" and kind != "video":
            missing.append("required video creative")
        elif requirement.media_type == "image" and kind not in {"image", "video"}:
            # A video frame can sometimes satisfy an image-like still requirement,
            # but only if visual inspection succeeded.
            if not (inspection and inspection.visual_inspection):
                missing.append("required image/still creative")

    # 3. Keyword coverage.
    significant = [
        token
        for token in requirement.keywords
        if token not in {
            "approval",
            "requires",
            "require",
            "placement",
            "creative",
            "shipped",
            "signed",
            "note",
            "handoff",
            "rule",
            "must",
            "display",
            "displayed",
            "shown",
            "visible",
            "use",
            "used",
            "uses",
        }
    ]

    coverage = 1.0
    matched_keywords: list[str] = []

    if significant:
        matched_keywords = [token for token in significant if token in combined]
        coverage = float(len(matched_keywords)) / float(len(significant))

        if coverage < 0.50:
            missing.append(
                f"keyword coverage {coverage:.2f} (matched {len(matched_keywords)}/{len(significant)})"
            )

    deterministic_ok = not missing

    # 4. AI-assisted matching is allowed only when it is grounded in evidenced terms.
    ai_ok = False
    ai_reason = ""

    if inspection and isinstance(inspection.data, dict):
        ai_match = inspection.data.get("matches_requirement")
        ai_terms_raw = inspection.data.get("matched_terms") or []

        ai_terms: list[str] = []
        for term in ai_terms_raw:
            norm_term = _normalize_text(term)
            if not norm_term:
                continue

            if norm_term in combined or norm_term in significant:
                ai_terms.append(norm_term)

        if isinstance(ai_match, bool) and ai_match and ai_terms:
            ai_ok = True
            ai_reason = f"AI matched evidenced terms: {', '.join(ai_terms[:8])}"
        elif isinstance(ai_match, bool) and ai_match and not ai_terms:
            ai_reason = "AI claimed match without evidenced matched_terms; ignored."
        elif isinstance(ai_match, bool) and not ai_match:
            ai_reason = "AI reported requirement not satisfied."

    visual_ok = bool(inspection and inspection.status == "success" and inspection.visual_inspection)

    # 5. Strict visual requirements cannot be satisfied by text fallback or metadata alone.
    if requirement.requires_strict_visual:
        if not visual_ok:
            return ApprovalResult(
                satisfied=False,
                basis="strict-visual-missing",
                reasons=reasons
                + missing
                + [
                    "The approval requirement demands visible creative evidence, "
                    "but no successful visual inspection was recorded."
                ],
                requires_visual=requirement.requires_visual,
                requires_strict_visual=True,
                visual_evidence_ok=False,
                confidence=requirement.confidence,
            )

        satisfied = deterministic_ok or ai_ok
        basis = "strict-visual-satisfied" if satisfied else "strict-visual-insufficient"

        return ApprovalResult(
            satisfied=satisfied,
            basis=basis,
            reasons=reasons + missing + ([ai_reason] if ai_reason else []),
            requires_visual=requirement.requires_visual,
            requires_strict_visual=True,
            visual_evidence_ok=True,
            confidence=requirement.confidence,
        )

    # 6. Non-strict approval can be satisfied by deterministic copy/media evidence,
    #    or by grounded AI interpretation.
    satisfied = deterministic_ok or ai_ok

    if satisfied:
        basis = "deterministic" if deterministic_ok else "ai-assisted"
    else:
        basis = "unsatisfied"

    return ApprovalResult(
        satisfied=satisfied,
        basis=basis,
        reasons=reasons + missing + ([ai_reason] if ai_reason else []),
        requires_visual=requirement.requires_visual,
        requires_strict_visual=False,
        visual_evidence_ok=visual_ok,
        confidence=requirement.confidence,
    )


def _load_ads() -> dict[str, dict[str, Any]]:
    db_path = DB_PATHS.get("ads")
    if not db_path:
        return {}

    path = Path(db_path)
    if not path.exists():
        return {}

    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row

    try:
        rows = conn.execute("SELECT * FROM ads").fetchall()
    finally:
        conn.close()

    return {str(row["ad_id"]): dict(row) for row in rows}


def _contains_visual_claim(text: Any) -> bool:
    return bool(_VISUAL_CLAIM_RE.search(str(text or "")))


def _contains_timestamp(text: Any) -> bool:
    return bool(_TIMESTAMP_RE.search(str(text or "")))


def _scrub_visual_claims(text: Any) -> str:
    original = str(text or "").strip()
    if not original:
        return ""

    if not _contains_visual_claim(original):
        return original

    sentences = _split_sentences(original)
    kept = [sentence for sentence in sentences if not _contains_visual_claim(sentence)]

    if kept:
        return " ".join(kept).strip()

    return ""


def _should_enhance_creative(
    request_row: dict[str, str],
    output_row: dict[str, Any],
    creative: list[Any],
    comparisons: list[Any],
) -> bool:
    if not _env_flag("GADINTEL_ENABLE_AI_ENHANCEMENT", "1"):
        return False

    question = str(request_row.get("question") or "")
    norm = _normalize_text(question)

    return any(term in norm for term in CREATIVE_TRIGGER_TERMS)


def _creative_requires_visual(question: str) -> bool:
    if not _env_flag("GADINTEL_ENABLE_CREATIVE_VISION", "1"):
        return False

    norm = _normalize_text(question)
    visual_terms = {
        "image",
        "video",
        "opening",
        "timestamp",
        "storefront",
        "artwork",
        "crop",
        "visible",
        "footage",
        "clip",
        "still",
        "scene",
        "inspect",
        "delivered",
        "actually",
    }

    return any(term in norm for term in visual_terms)


def _selected_ad_ids(allocations: list[Any]) -> list[str]:
    ad_ids: list[str] = []

    for alloc in allocations:
        if not isinstance(alloc, dict):
            continue

        ad_id = str(alloc.get("ad_variant_id") or "").strip()
        if ad_id and ad_id not in ad_ids:
            ad_ids.append(ad_id)

    return ad_ids


def _build_enhancement_prompt(
    case_id: str,
    request_row: dict[str, str],
    output_row: dict[str, Any],
    allocations: list[Any],
    decision_metrics: list[Any],
    creative: list[Any],
    comparisons: list[Any],
    evidence_refs: list[Any],
    ads: dict[str, dict[str, Any]],
    inspections: dict[str, MediaInspection],
) -> str:
    ad_blocks: list[str] = []

    for ad_id in _selected_ad_ids(allocations):
        ad = ads.get(ad_id, {"ad_id": ad_id})
        ad_blocks.append(
            "AD "
            + ad_id
            + ": copy="
            + str(ad.get("ad_copy") or "")
            + " | cta="
            + str(ad.get("cta") or "")
            + " | media_path="
            + str(ad.get("media_path") or "")
            + " | brand="
            + str(ad.get("brand") or "")
        )

    inspection_blocks: list[str] = []

    for ad_id, inspection in inspections.items():
        inspection_blocks.append(
            f"INSPECTION {ad_id}: status={inspection.status}; "
            f"visual_inspection={inspection.visual_inspection}; "
            f"model={inspection.model}; data={json.dumps(inspection.data, ensure_ascii=False)[:2000]}"
        )

    return (
        "You are assisting a deterministic campaign agent. "
        "Do not change allocations, budget, caps, or metric calculations. "
        "Only improve creative recommendations, proposed future tests, evidence notes, and rationale language.\n\n"
        f"Case ID: {case_id}\n"
        f"Campaign ID: {request_row.get('campaign_id', '')}\n"
        f"Question: {request_row.get('question', '')}\n"
        f"As of: {request_row.get('as_of', '')}\n"
        f"Decision deadline: {request_row.get('decision_deadline', '')}\n"
        f"Budget USD: {request_row.get('budget_usd', '')}\n"
        f"Objective: {request_row.get('objective', '')}\n"
        f"Success event: {request_row.get('success_event', '')}\n"
        f"Secondary metric: {request_row.get('secondary_metric', '')}\n"
        f"Secondary operator: {request_row.get('secondary_operator', '')}\n"
        f"Secondary limit pct: {request_row.get('secondary_limit_pct', '')}\n\n"
        "Current allocations JSON:\n"
        + _dump_json(allocations)
        + "\n\n"
        "Current decision metrics JSON:\n"
        + _dump_json(decision_metrics)
        + "\n\n"
        "Current creative recommendations JSON:\n"
        + _dump_json(creative)
        + "\n\n"
        "Current comparisons JSON:\n"
        + _dump_json(comparisons)
        + "\n\n"
        "Current evidence refs JSON:\n"
        + _dump_json(evidence_refs)
        + "\n\n"
        "Ad catalog facts:\n"
        + "\n".join(ad_blocks)
        + "\n\n"
        "Media inspection facts:\n"
        + "\n".join(inspection_blocks)
        + "\n\n"
        "Rules:\n"
        "- Do not invent completed A/B results. Only propose future tests.\n"
        "- Do not claim visual inspection unless an inspection block says visual_inspection=True.\n"
        "- If visual_inspection=False, recommendations must be metadata-only and must not mention visible/on-screen/image/video/frame/storefront/artwork/crop evidence.\n"
        "- Keep proposed tests concrete: arms, varied, held_fixed, decision_rule.\n"
        "- Evidence refs must use source_id values that exist in the case context, such as case_id, scope_id, ad_id, report IDs already present, or video-segment IDs already present.\n"
        "- Return JSON only with fields: creative_recommendations, comparisons, evidence_refs, rationale_addition.\n"
    )


def _sanitize_enhancement_payload(
    payload: dict[str, Any],
    allocated_ad_ids: set[str],
    visual_success_by_ad: dict[str, bool],
    existing_evidence_sources: set[str],
) -> dict[str, Any]:
    case_visual_success = any(visual_success_by_ad.values())

    creative_out: list[dict[str, Any]] = []
    comparisons_out: list[dict[str, Any]] = []
    evidence_out: list[dict[str, Any]] = []

    for rec in payload.get("creative_recommendations") or []:
        if not isinstance(rec, dict):
            continue

        ad_id_raw = rec.get("ad_variant_id")
        ad_id = str(ad_id_raw).strip() if ad_id_raw is not None else None

        # Allow null for a new idea. Non-null recommendations must refer to
        # an allocated or inspected ad in this case.
        if ad_id is not None and ad_id not in allocated_ad_ids and ad_id not in visual_success_by_ad:
            continue

        allowed_visual = bool(visual_success_by_ad.get(ad_id or "", False))

        element = str(rec.get("element") or "").strip()
        proposed_change = str(rec.get("proposed_change") or "").strip()
        reference = rec.get("reference")
        reason = str(rec.get("reason") or "").strip()
        source_id = rec.get("source_id")

        if not allowed_visual:
            if reference is not None and (_contains_visual_claim(reference) or _contains_timestamp(reference)):
                reference = None

            proposed_change = _scrub_visual_claims(proposed_change)
            reason = _scrub_visual_claims(reason)
            element = _scrub_visual_claims(element)

        if not element or not proposed_change:
            continue

        clean: dict[str, Any] = {
            "ad_variant_id": ad_id,
            "element": element,
            "proposed_change": proposed_change,
        }

        if reference is not None:
            clean["reference"] = str(reference).strip()

        if reason:
            clean["reason"] = reason

        if source_id:
            source = str(source_id).strip()
            if allowed_visual or source in allocated_ad_ids or source in existing_evidence_sources:
                clean["source_id"] = source

        creative_out.append(clean)

    for comp in payload.get("comparisons") or []:
        if not isinstance(comp, dict):
            continue

        # Phase 3B must not invent completed comparisons.
        if comp.get("status") != "proposed":
            continue

        if any(not isinstance(comp.get(k), list) for k in ("arms", "varied", "held_fixed")):
            continue
        arms = [str(x).strip() for x in comp["arms"] if str(x).strip()]
        varied = [str(x).strip() for x in comp["varied"] if str(x).strip()]
        held_fixed = [str(x).strip() for x in comp["held_fixed"] if str(x).strip()]
        decision_rule = str(comp.get("decision_rule") or "").strip()

        if len(arms) < 2 or not varied or not held_fixed or not decision_rule:
            continue

        if not case_visual_success:
            decision_rule = _scrub_visual_claims(decision_rule)
            varied = [item for item in varied if not _contains_visual_claim(item)]

        if not decision_rule or not varied:
            continue

        comparisons_out.append(
            {
                "status": "proposed",
                "comparison_id": None,
                "arms": arms,
                "varied": varied,
                "held_fixed": held_fixed,
                "decision_rule": decision_rule,
            }
        )

    for ev in payload.get("evidence_refs") or []:
        if not isinstance(ev, dict):
            continue

        source_id = str(ev.get("source_id") or "").strip()
        detail = str(ev.get("detail") or "").strip()

        if not source_id or not detail:
            continue

        if _contains_visual_claim(detail):
            allowed = bool(visual_success_by_ad.get(source_id, False)) or case_visual_success
            if not allowed:
                continue

        if source_id not in allocated_ad_ids and source_id not in existing_evidence_sources:
            # Allow case-local IDs that are obviously contextual.
            if not (source_id.startswith("case_") or source_id.startswith("scope_") or source_id.startswith("ad_")):
                continue

        evidence_out.append(
            {
                "source_id": source_id,
                "detail": detail,
            }
        )

    rationale_addition = str(payload.get("rationale_addition") or "").strip()
    if not case_visual_success:
        rationale_addition = _scrub_visual_claims(rationale_addition)

    return {
        "creative_recommendations": creative_out,
        "comparisons": comparisons_out,
        "evidence_refs": evidence_out,
        "rationale_addition": rationale_addition,
    }


def _unique_key(item: Any) -> str:
    return json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _merge_unique(existing: list[Any], additions: list[Any]) -> list[Any]:
    seen = {_unique_key(item) for item in existing if isinstance(item, dict)}

    for item in additions:
        if not isinstance(item, dict):
            continue

        key = _unique_key(item)
        if key in seen:
            continue

        existing.append(item)
        seen.add(key)

    return existing


def _enhance_with_ai(
    case_id: str,
    request_row: dict[str, str],
    output_row: dict[str, Any],
    allocations: list[Any],
    decision_metrics: list[Any],
    creative: list[Any],
    comparisons: list[Any],
    evidence_refs: list[Any],
    ads: dict[str, dict[str, Any]],
    inspections_by_ad: dict[str, MediaInspection],
    visual_success_by_ad: dict[str, bool],
) -> dict[str, Any]:
    allocated_ad_ids = set(_selected_ad_ids(allocations))
    question = str(request_row.get("question") or "")

    # Optionally inspect media for creative recommendations if no approval
    # inspection already exists and the request appears to need visual context.
    if _creative_requires_visual(question):
        for ad_id in sorted(allocated_ad_ids)[:2]:
            if ad_id in inspections_by_ad:
                continue
            ad = ads.get(ad_id, {"ad_id": ad_id})
            inspection = _get_cached_visual_inspection(
                case_id=case_id,
                ad_id=ad_id,
                ad=ad,
                purpose="creative_recommendation",
                required=False,
            )

            if inspection is None:
                continue
            inspections_by_ad[ad_id] = inspection
            if inspection.status == "success" and inspection.visual_inspection:
                visual_success_by_ad[ad_id] = True

    existing_evidence_sources: set[str] = set()

    for ev in evidence_refs:
        if isinstance(ev, dict):
            source = str(ev.get("source_id") or "").strip()
            if source:
                existing_evidence_sources.add(source)

    prompt = _build_enhancement_prompt(
        case_id=case_id,
        request_row=request_row,
        output_row=output_row,
        allocations=allocations,
        decision_metrics=decision_metrics,
        creative=creative,
        comparisons=comparisons,
        evidence_refs=evidence_refs,
        ads=ads,
        inspections=inspections_by_ad,
    )

    cache_hits_before = USAGE.cache_hits
    result = AI_CLIENT.chat_json_result(
        system=(
            "You are a precise marketing campaign analyst. "
            "Return valid JSON only. "
            "Do not change deterministic allocations or metrics. "
            "Do not claim visual evidence unless the supplied inspection facts say visual_inspection=true."
        ),
        user=prompt,
        images=[],
        max_tokens=1400,
        temperature=0.0,
        require_visual=False,
        allow_text_fallback=True,
    )

    append_trace_event(
        {
            "event": "ai_enhancement",
            "case_id": case_id,
            "status": "success" if result.ok else "failed",
            "cached": USAGE.cache_hits > cache_hits_before,
            "model": result.model,
            "provider": result.provider,
            "visual_inspection": any(visual_success_by_ad.values()),
            "fallback": bool(result.fallback),
            "error": result.error,
        }
    )

    if not result.ok:
        print(f"{case_id}: AI enhancement unavailable; retaining deterministic output ({result.error}).", flush=True)

        return {
            "creative_recommendations": [],
            "comparisons": [],
            "evidence_refs": [],
            "rationale_addition": "",
        }

    payload = result.data or {}
    for name in ("creative_recommendations", "comparisons", "evidence_refs"):
        if not isinstance(payload.get(name), list):
            payload[name] = []

    return _sanitize_enhancement_payload(
        payload=payload,
        allocated_ad_ids=allocated_ad_ids,
        visual_success_by_ad=visual_success_by_ad,
        existing_evidence_sources=existing_evidence_sources,
    )


def enhance_rows(
    request_rows: list[dict[str, str]],
    output_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    ads = _load_ads()
    out_by_case = {str(row.get("case_id")): row for row in output_rows}

    enhanced: list[dict[str, Any]] = []
    state_dir = os.getenv("GADINTEL_STATE_DIR", "").strip()
    checkpoint = Path(state_dir) / "partial_output.csv" if state_dir else None
    if checkpoint is not None:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        if checkpoint.exists():
            checkpoint.replace(checkpoint.with_name("previous_partial_output.csv"))
    ai_cases_used = 0
    max_ai_cases = _env_int("GADINTEL_MAX_AI_CASES", 200)

    append_trace_event(
        {
            "event": "phase3b_start",
            "requests_csv": str(REQUESTS_CSV),
            "output_csv": str(OUTPUT_CSV),
            "trace_path": str(SCORED_TRACE_PATH),
            "usage_report": str(USAGE_REPORT),
            "request_count": len(request_rows),
            "require_ai": require_ai(),
            "require_vision_success": require_vision_success(),
            "api_attempts_remaining_at_start": AI_CLIENT.remaining_attempts(),
        }
    )

    for request_row in request_rows:
        case_id = str(request_row.get("case_id") or "")
        row = out_by_case.get(case_id)

        if row is None:
            raise RuntimeError(f"Missing Phase 3A output row for {case_id}")

        row = dict(row)

        allocations = _load_json_array(row.get("allocations_json"), "allocations_json", case_id)
        decision_metrics = _load_json_array(row.get("decision_metrics_json"), "decision_metrics_json", case_id)
        creative = _load_json_array(row.get("creative_recommendations_json"), "creative_recommendations_json", case_id)
        comparisons = _load_json_array(row.get("comparisons_json"), "comparisons_json", case_id)
        evidence_refs = _load_json_array(row.get("evidence_refs_json"), "evidence_refs_json", case_id)

        requirement = parse_approval_requirement(str(request_row.get("question") or ""))

        inspections_by_ad: dict[str, MediaInspection] = {}
        visual_success_by_ad: dict[str, bool] = {}
        approval_warnings: list[str] = []

        for alloc in allocations:
            if not isinstance(alloc, dict):
                continue

            ad_id = str(alloc.get("ad_variant_id") or "")
            scope = alloc.get("scope") or {}
            scope_id = str(scope.get("scope_id") or "") if isinstance(scope, dict) else ""

            ad = ads.get(ad_id, {"ad_id": ad_id})

            if requirement.raw:
                needs_visual_evidence = bool(
                    requirement.requires_strict_visual
                    or requirement.requires_visual
                    or requirement.media_type
                )

                inspection = None
                if needs_visual_evidence:
                    inspection = _get_cached_visual_inspection(
                        case_id=case_id,
                        ad_id=ad_id,
                        ad=ad,
                        purpose="placement_approval",
                        required=bool(requirement.requires_strict_visual),
                    )

                if inspection is not None:
                    inspections_by_ad[ad_id] = inspection
                    if inspection.status == "success" and inspection.visual_inspection:
                        visual_success_by_ad[ad_id] = True

                approval = evaluate_placement_approval(requirement, ad, inspection)

                append_trace_event(
                    {
                        "event": "placement_approval_check",
                        "case_id": case_id,
                        "ad_variant_id": ad_id,
                        "scope_id": scope_id,
                        "requirement_text": requirement.raw,
                        "requires_visual": bool(requirement.requires_visual),
                        "requires_strict_visual": bool(requirement.requires_strict_visual),
                        "confidence": requirement.confidence,
                        "satisfied": bool(approval.satisfied),
                        "basis": approval.basis,
                        "reasons": approval.reasons,
                        "inspection_status": inspection.status if inspection else "not-required",
                        "visual_inspection": bool(inspection.visual_inspection) if inspection else False,
                        "model": inspection.model if inspection else "",
                        "error": inspection.error if inspection else None,
                    }
                )

                if not approval.satisfied:
                    message = (
                        f"Placement approval not satisfied for {ad_id} in {scope_id}: "
                        f"basis={approval.basis}; reasons={approval.reasons}"
                    )

                    should_raise = (
                        require_ai()
                        and requirement.confidence == "high"
                        and inspection is not None
                        and inspection.status == "failed"
                        and "budget" not in (inspection.error or "").lower()
                    )

                    if should_raise:
                        print(f"{case_id}: unresolved visual approval; see trace and evaluator.", flush=True)

                    approval_warnings.append(message)

        if _should_enhance_creative(request_row, row, creative, comparisons):
            if ai_cases_used < max_ai_cases:
                ai_cases_used += 1

                additions = _enhance_with_ai(
                    case_id=case_id,
                    request_row=request_row,
                    output_row=row,
                    allocations=allocations,
                    decision_metrics=decision_metrics,
                    creative=creative,
                    comparisons=comparisons,
                    evidence_refs=evidence_refs,
                    ads=ads,
                    inspections_by_ad=inspections_by_ad,
                    visual_success_by_ad=visual_success_by_ad,
                )

                creative = _merge_unique(creative, additions.get("creative_recommendations", []))
                comparisons = _merge_unique(comparisons, additions.get("comparisons", []))
                evidence_refs = _merge_unique(evidence_refs, additions.get("evidence_refs", []))

                rationale_addition = str(additions.get("rationale_addition") or "").strip()
                if rationale_addition:
                    row["rationale"] = (str(row.get("rationale") or "") + " " + rationale_addition).strip()
            else:
                if ai_cases_used >= max_ai_cases:
                    reason = "GADINTEL_MAX_AI_CASES reached"
                else:
                    reason = "API attempt budget exhausted or reserved"

                append_trace_event(
                    {
                        "event": "ai_enhancement_skipped",
                        "case_id": case_id,
                        "reason": reason,
                        "api_attempts_remaining": AI_CLIENT.remaining_attempts(),
                    }
                )

        if approval_warnings:
            note = " Approval check: " + "; ".join(approval_warnings)
            row["rationale"] = (str(row.get("rationale") or "") + note).strip()

        row["allocations_json"] = _dump_json(allocations)
        row["decision_metrics_json"] = _dump_json(decision_metrics)
        row["creative_recommendations_json"] = _dump_json(creative)
        row["comparisons_json"] = _dump_json(comparisons)
        row["evidence_refs_json"] = _dump_json(evidence_refs)

        enhanced.append(row)
        if checkpoint is not None:
            temp = checkpoint.with_suffix(".tmp")
            _write_csv(temp, enhanced)
            temp.replace(checkpoint)
        if len(enhanced) % 25 == 0:
            print(f"Phase 3B: {len(enhanced)}/{len(request_rows)} cases processed; {AI_CLIENT.remaining_attempts()} new API attempts available.", flush=True)

    append_trace_event(
        {
            "event": "phase3b_complete",
            "ai_cases_used": ai_cases_used,
            "usage_totals": USAGE.totals(),
        }
    )

    return enhanced


def main() -> None:
    ensure_runtime_dirs()

    requests_path = Path(REQUESTS_CSV)
    output_path = Path(OUTPUT_CSV)

    if not requests_path.exists():
        raise RuntimeError(f"Missing requests CSV: {requests_path}")

    if not output_path.exists():
        raise RuntimeError(
            f"Missing Phase 3A output CSV: {output_path}. "
            "Run the deterministic Phase 3A agent first, then Phase 3B."
        )

    request_rows = _read_csv(requests_path)
    output_rows = _read_csv(output_path)

    if len(output_rows) != len(request_rows):
        raise RuntimeError(
            f"Row count mismatch: requests={len(request_rows)}, output={len(output_rows)}"
        )

    enhanced_rows = enhance_rows(request_rows, output_rows)
    temp_output = output_path.with_name(output_path.name + ".tmp")
    _write_csv(temp_output, enhanced_rows)
    temp_output.replace(output_path)

    write_usage_report(
        request_count=len(request_rows),
        output_path=Path(USAGE_REPORT),
        force=True,
    )

    totals = USAGE.totals()

    if require_ai() and int(totals.get("calls", 0)) == 0:
        raise RuntimeError(
            "GADINTEL_REQUIRE_AI=1, but the Phase 3B run recorded zero successful model calls."
        )

    if require_vision_success() and int(totals.get("vision_failed_calls", 0)) > 0:
        raise RuntimeError(
            "GADINTEL_REQUIRE_VISION_SUCCESS=1, but the Phase 3B run recorded failed vision calls."
        )

    print(f"Phase 3B complete. Wrote enhanced output to {output_path}")
    print(f"Phase 3B trace: {SCORED_TRACE_PATH}")
    print(f"Phase 3B usage report: {USAGE_REPORT}")


if __name__ == "__main__":
    main()