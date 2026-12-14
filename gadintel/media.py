from __future__ import annotations

import base64
import io
import mimetypes
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import DATASET_ROOT, MEDIA_DIR, ROOT
from .ai import AI_CLIENT, require_ai


TRUTHY = {"1", "true", "yes", "on", "y"}

IMAGE_EXTS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".gif",
    ".bmp",
}

VIDEO_EXTS = {
    ".mp4",
    ".mov",
    ".m4v",
    ".avi",
    ".mkv",
    ".webm",
}

DEFAULT_MEDIA_SYSTEM = (
    "You are a careful advertising creative inspector. "
    "Return valid JSON only. "
    "Do not claim visual inspection unless images or video frames were successfully supplied and processed. "
    "If no visual media is available, answer only from supplied metadata and say that no visual inspection occurred."
)


def _env_flag(name: str, default: str = "0") -> bool:
    return os.getenv(name, default).strip().lower() in TRUTHY


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)).strip())
    except Exception:
        return default


@dataclass
class MediaBundle:
    urls: list[str]
    frames_extracted: int
    kind: str
    path: str | None


@dataclass
class MediaInspection:
    status: str
    visual_inspection: bool
    data: dict[str, Any]
    model: str
    images_sent: int
    frames_extracted: int
    fallback: bool
    error: str | None
    provider: str
    ad_id: str
    media_path: str
    media_kind: str
    evidence_detail: str | None = None


def _data_url(data: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def _resolve_media_path(media_path: str) -> Path | None:
    raw = str(media_path or "").strip()
    if not raw:
        return None

    p = Path(raw).expanduser()

    candidates: list[Path] = []

    if p.is_absolute():
        candidates.append(p)
    else:
        candidates.extend(
            [
                DATASET_ROOT / p,
                MEDIA_DIR / p,
                ROOT / p,
                ROOT / "dataset" / p,
            ]
        )

        # Common stored forms:
        # - "media/brand/file.jpg"
        # - "brand/file.jpg"
        if raw.startswith("media/"):
            candidates.append(DATASET_ROOT / raw)
        else:
            candidates.append(MEDIA_DIR / raw)

    for candidate in candidates:
        try:
            if candidate.exists() and candidate.is_file():
                return candidate.resolve()
        except Exception:
            continue

    # Last resort: search by filename under media/.
    try:
        matches = list(MEDIA_DIR.rglob(p.name))
        if matches:
            return matches[0].resolve()
    except Exception:
        pass

    return None


def _image_data_url(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None

    mime = mimetypes.guess_type(str(path))[0] or "image/jpeg"
    if not mime.startswith("image/"):
        return None

    max_dim = _env_int("GADINTEL_MAX_IMAGE_DIMENSION", 768)
    quality = _env_int("GADINTEL_JPEG_QUALITY", 80)

    try:
        from PIL import Image

        with Image.open(path) as im:
            im = im.convert("RGB")
            if max(im.size) > max_dim:
                im.thumbnail((max_dim, max_dim))

            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=quality, optimize=True)
            return _data_url(buf.getvalue(), "image/jpeg")
    except Exception:
        try:
            return _data_url(path.read_bytes(), mime)
        except Exception:
            return None


def _video_frame_data_urls(path: Path, max_frames: int) -> tuple[list[str], int]:
    if max_frames <= 0:
        return [], 0

    try:
        import cv2
    except Exception:
        return [], 0

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return [], 0

    urls: list[str] = []
    max_dim = _env_int("GADINTEL_MAX_IMAGE_DIMENSION", 768)
    quality = _env_int("GADINTEL_JPEG_QUALITY", 80)

    def encode_frame(frame: Any) -> str | None:
        try:
            h, w = frame.shape[:2]
            largest = max(h, w)
            if largest > max_dim:
                scale = float(max_dim) / float(largest)
                frame = cv2.resize(
                    frame,
                    (int(w * scale), int(h * scale)),
                    interpolation=cv2.INTER_AREA,
                )

            ok, buf = cv2.imencode(
                ".jpg",
                frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), quality],
            )
            if not ok:
                return None

            return _data_url(buf.tobytes(), "image/jpeg")
        except Exception:
            return None

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    except Exception:
        total_frames = 0

    if total_frames > 0:
        if total_frames <= max_frames:
            indices = list(range(total_frames))
        else:
            indices = [
                int((i + 0.5) * total_frames / max_frames)
                for i in range(max_frames)
            ]

        for idx in indices:
            try:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if not ok:
                    continue

                url = encode_frame(frame)
                if url:
                    urls.append(url)
            except Exception:
                continue
    else:
        # Fallback for containers with unreliable frame counts.
        count = 0
        while count < max_frames:
            try:
                ok, frame = cap.read()
                if not ok:
                    break

                url = encode_frame(frame)
                if url:
                    urls.append(url)

                count += 1
            except Exception:
                break

    try:
        cap.release()
    except Exception:
        pass

    return urls, len(urls)


def _collect_media(ad: dict[str, Any]) -> MediaBundle:
    media_path = str(ad.get("media_path") or "")
    resolved = _resolve_media_path(media_path)

    if resolved is None:
        return MediaBundle(
            urls=[],
            frames_extracted=0,
            kind="missing",
            path=media_path or None,
        )

    limit = _env_int("GADINTEL_MAX_IMAGES_PER_CASE", 2)
    if limit <= 0:
        return MediaBundle(
            urls=[],
            frames_extracted=0,
            kind="limited",
            path=str(resolved),
        )

    suffix = resolved.suffix.lower()

    if suffix in IMAGE_EXTS:
        url = _image_data_url(resolved)
        return MediaBundle(
            urls=[url] if url else [],
            frames_extracted=0,
            kind="image",
            path=str(resolved),
        )

    if suffix in VIDEO_EXTS:
        frame_limit = min(limit, _env_int("GADINTEL_VIDEO_FRAMES", 2))
        urls, extracted = _video_frame_data_urls(resolved, frame_limit)
        return MediaBundle(
            urls=urls[:limit],
            frames_extracted=extracted,
            kind="video",
            path=str(resolved),
        )

    return MediaBundle(
        urls=[],
        frames_extracted=0,
        kind="unsupported",
        path=str(resolved),
    )


def get_media_images(ad: dict[str, Any], max_images: int | None = None) -> list[str]:
    """
    Backward-compatible Phase 3A/3B helper.

    Returns a list of data URLs suitable for an OpenAI-compatible vision call.
    """
    bundle = _collect_media(ad)

    if max_images is not None:
        if max_images <= 0:
            return []
        return bundle.urls[:max_images]

    return bundle.urls


def _make_evidence_detail(
    *,
    visual_inspection: bool,
    ad_id: str,
    model: str,
    data: dict[str, Any],
) -> str | None:
    if not visual_inspection:
        return None

    summary = (
        data.get("scene_description")
        or data.get("visual_summary")
        or data.get("notes")
        or "Creative inspected."
    )

    summary = str(summary or "").strip().replace("\n", " ")
    if len(summary) > 240:
        summary = summary[:237].rstrip() + "..."

    return f"Visual inspection of {ad_id} using {model}: {summary}"


def inspect_media_with_ai(
    ad: dict[str, Any],
    user_prompt: str,
    system_prompt: str | None = None,
    images: list[str] | None = None,
    model: str | None = None,
    max_tokens: int = 1200,
    require_visual: bool = False,
    allow_text_fallback: bool = True,
    purpose: str = "generic",
) -> MediaInspection:
    """
    Backward-compatible media inspection API.

    Important policy:
    - require_visual=True forbids text fallback.
    - A failed vision call is never reported as visual_inspection=True.
    - Text fallback after vision failure is labeled metadata_only/non-visual.
    """
    ad_id = str(ad.get("ad_id") or ad.get("ad_variant_id") or "")
    media_path = str(ad.get("media_path") or "")

    bundle = _collect_media(ad)

    if images is None:
        image_list = bundle.urls
        frames_extracted = bundle.frames_extracted
        media_kind = bundle.kind
    else:
        image_list = list(images or [])
        frames_extracted = bundle.frames_extracted if bundle.kind == "video" else 0
        media_kind = bundle.kind or "provided"

    default_model = (
        AI_CLIENT.default_vision_model
        if image_list
        else AI_CLIENT.default_text_model
    )
    use_model = model or default_model

    if require_visual and not image_list:
        return MediaInspection(
            status="failed",
            visual_inspection=False,
            data={},
            model=use_model,
            images_sent=0,
            frames_extracted=frames_extracted,
            fallback=False,
            error="Required visual inspection, but no media frames/images were available.",
            provider=getattr(AI_CLIENT, "provider", "unknown"),
            ad_id=ad_id,
            media_path=media_path,
            media_kind=media_kind,
            evidence_detail=None,
        )

    try:
        available = AI_CLIENT.available()
    except Exception as exc:
        return MediaInspection(
            status="failed",
            visual_inspection=False,
            data={},
            model=use_model,
            images_sent=len(image_list),
            frames_extracted=frames_extracted,
            fallback=False,
            error=str(exc),
            provider=getattr(AI_CLIENT, "provider", "unknown"),
            ad_id=ad_id,
            media_path=media_path,
            media_kind=media_kind,
            evidence_detail=None,
        )

    if not available:
        status = "failed" if require_ai() else "skipped"
        error = (
            "AI client unavailable and GADINTEL_REQUIRE_AI=1."
            if require_ai()
            else "AI client unavailable; continuing without AI."
        )
        return MediaInspection(
            status=status,
            visual_inspection=False,
            data={},
            model=use_model,
            images_sent=len(image_list),
            frames_extracted=frames_extracted,
            fallback=False,
            error=error,
            provider=getattr(AI_CLIENT, "provider", "unknown"),
            ad_id=ad_id,
            media_path=media_path,
            media_kind=media_kind,
            evidence_detail=None,
        )

    system = system_prompt or DEFAULT_MEDIA_SYSTEM

    result = AI_CLIENT.chat_json_result(
        system=system,
        user=user_prompt,
        images=image_list,
        model=model,
        max_tokens=max_tokens,
        temperature=0.0,
        require_visual=require_visual,
        allow_text_fallback=allow_text_fallback and not require_visual,
    )

    data = result.data or {}

    if result.ok and result.modality == "vision" and result.visual_inspection and image_list:
        status = "success"
        visual_inspection = True
        fallback = False
    elif result.ok and result.fallback:
        status = "metadata_only"
        visual_inspection = False
        fallback = True
    elif result.ok:
        if image_list and result.modality == "vision":
            status = "success"
            visual_inspection = bool(result.visual_inspection)
            fallback = False
        else:
            status = "metadata_only"
            visual_inspection = False
            fallback = bool(result.fallback)
    else:
        status = "failed"
        visual_inspection = False
        fallback = bool(result.fallback)

    evidence_detail = _make_evidence_detail(
        visual_inspection=visual_inspection,
        ad_id=ad_id,
        model=result.model or use_model,
        data=data,
    )

    return MediaInspection(
        status=status,
        visual_inspection=visual_inspection,
        data=data,
        model=result.model or use_model,
        images_sent=len(image_list),
        frames_extracted=frames_extracted,
        fallback=fallback,
        error=result.error,
        provider=result.provider or getattr(AI_CLIENT, "provider", "unknown"),
        ad_id=ad_id,
        media_path=media_path,
        media_kind=media_kind,
        evidence_detail=evidence_detail,
    )


def inspect_ad_media(
    ad: dict[str, Any],
    user_prompt: str,
    system_prompt: str | None = None,
    images: list[str] | None = None,
    model: str | None = None,
    max_tokens: int = 1200,
    require_visual: bool = False,
    allow_text_fallback: bool = True,
    purpose: str = "generic",
) -> MediaInspection:
    """
    Preferred Phase 3B policy wrapper.

    Currently identical to inspect_media_with_ai(), but kept as a distinct
    name so future policy changes do not break backward compatibility.
    """
    return inspect_media_with_ai(
        ad=ad,
        user_prompt=user_prompt,
        system_prompt=system_prompt,
        images=images,
        model=model,
        max_tokens=max_tokens,
        require_visual=require_visual,
        allow_text_fallback=allow_text_fallback,
        purpose=purpose,
    )