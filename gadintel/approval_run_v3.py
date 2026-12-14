"""Execute the render-aware approval jobs with the existing metered AI client.

The result file is a diagnostic/checkpoint, not a manually patched output CSV.
Replaying the same jobs uses the normal content-addressed API response cache.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Callable

from .approval_v3 import SYSTEM, batch_input, make_batches, render, validate_batch


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def run_approval_jobs(views, ai, usage, *, checkpoint: Path, progress: Callable[[str], None] = print):
    """Run all jobs; a malformed/missing result remains unknown. Never allocate here."""
    for i, view in enumerate(views, 1):
        render(view)
        if i % 10 == 0 or i == len(views):
            progress(f'Rendered {i}/{len(views)} asset views')
    batches = make_batches(views)
    start = usage.totals()
    report = {'format': 'gadintel-v3-approval-results-v1', 'started_at': datetime.now(timezone.utc).isoformat(),
              'usage_at_start': start, 'usage_at_end': start, 'new_usage_delta': {},
              'planned_batches': len(batches), 'batches': [], 'decisions': {},
              'media_errors': [{'view': v.key, 'error': v.error} for v in views if v.error],
              'complete': False}
    # Decode failures are explicitly unresolved, not dropped from coverage.
    for view in views:
        if view.error:
            report['decisions'].update(validate_batch([view], {}, False))
    _write_json(checkpoint, report)
    for index, batch in enumerate(batches, 1):
        user, images = batch_input(batch)
        before = usage.totals()
        # No metadata-only fallback may turn a missing image into approval.
        try:
            response = ai.chat_json_result(system=SYSTEM, user=user, images=images,
                                          max_tokens=5000, temperature=0.0,
                                          require_visual=bool(images), allow_text_fallback=False)
            ok = bool(response.ok and not response.fallback)
            visual = bool(ok and response.visual_inspection and images)
            payload = response.data if ok else None
            provider, model = response.provider, response.model
            error = None if ok else 'Model response unavailable or unsuccessful; no clearance inferred.'
        except Exception as exc:
            ok = visual = False
            payload = None
            provider = getattr(ai, 'provider', 'unknown')
            model = getattr(ai, 'default_vision_model', 'unknown')
            error = f'Model invocation failed ({type(exc).__name__}); no clearance inferred.'
        decisions = validate_batch(batch, payload, visual)
        after = usage.totals()
        counts = dict(Counter(x['status'] for x in decisions.values()))
        event = {'batch': index, 'timestamp_utc': datetime.now(timezone.utc).isoformat(),
                 'view_keys': [v.key for v in batch], 'task_ids': sorted(decisions),
                 'prompt_sha256': hashlib.sha256((SYSTEM+'\n'+user).encode()).hexdigest(),
                 'image_sha256': [hashlib.sha256(x.encode()).hexdigest() for x in images],
                 'provider': provider, 'model': model, 'success': ok, 'visual_success': visual,
                 'error': error, 'response_cached': after['cache_hits'] > before['cache_hits'],
                 'new_api_attempts': int(after['api_attempts_used'] - before['api_attempts_used']),
                 'status_counts': counts}
        report['batches'].append(event)
        for task_id, decision in decisions.items():
            decision['batch'] = index
            decision['model'] = model
            decision['provider'] = provider
            decision['response_cached'] = event['response_cached']
        report['decisions'].update(decisions)
        report['usage_at_end'] = after
        report['new_usage_delta'] = {k: after[k] - start[k] for k in after if k in start and k != 'api_attempt_limit'}
        _write_json(checkpoint, report)
        progress(f'Batch {index}/{len(batches)} | {counts} | new attempts: {event["new_api_attempts"]} | remaining: {ai.remaining_attempts()}')
    report['complete'] = True
    report['completed_at'] = datetime.now(timezone.utc).isoformat()
    report['status_counts'] = dict(Counter(x['status'] for x in report['decisions'].values()))
    _write_json(checkpoint, report)
    return report
