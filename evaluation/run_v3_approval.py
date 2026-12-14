"""Explicitly authorized, capped visual recovery; leave original V1 state intact."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code'))


def prepare_state(source: Path, destination: Path, extra: int) -> tuple[int, str]:
    original = source.read_bytes()
    src = json.loads(original)
    fingerprint = hashlib.sha256(original).hexdigest()
    old_limit = int(src['attempt_limit'])
    old_used = int(src['attempts_used'])
    # Never reset attempts, usage, timestamps or response entries.
    if src.get('version') != 1 or not 0 <= old_used <= old_limit or old_limit + extra > 400:
        raise RuntimeError('Unexpected recovery state or unsafe attempt limit')
    dest = destination / 'ai_state.json'
    manifest = destination / 'v3_migration.json'
    target = old_limit + extra
    if dest.exists():
        provenance = json.loads(manifest.read_text(encoding='utf-8'))
        if provenance != {'source_sha256': fingerprint, 'original_limit': old_limit, 'new_limit': target}:
            raise RuntimeError('Existing V3 state has different provenance; do not overwrite it.')
        saved = json.loads(dest.read_text(encoding='utf-8'))
        if saved['attempt_limit'] != target or not old_used <= saved['attempts_used'] <= target:
            raise RuntimeError('Invalid existing V3 state budget')
    else:
        destination.mkdir(parents=True, exist_ok=True)
        src['attempt_limit'] = target
        tmp = dest.with_suffix('.tmp')
        tmp.write_text(json.dumps(src, ensure_ascii=False), encoding='utf-8')
        manifest.write_text(json.dumps({'source_sha256': fingerprint, 'original_limit': old_limit,
                                        'new_limit': target}, indent=2), encoding='utf-8')
        tmp.replace(dest)
    return target, fingerprint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', action='store_true', help='Authorize the additional bounded Gemini requests')
    parser.add_argument('--additional-attempts', type=int, default=30)
    args = parser.parse_args()
    if not args.live:
        parser.error('No live API calls permitted without --live. Use prepare_v3_approval.py for preflight.')
    if not 1 <= args.additional_attempts <= 30:
        parser.error('Choose 1 to 30 additional attempts, including retries.')
    if not (os.getenv('GEMINI_API_KEY') or os.getenv('GOOGLE_API_KEY')):
        raise RuntimeError('Gemini key is not present in this terminal. Configure it securely before running.')
    if os.getenv('OPENAI_API_KEY'):
        raise RuntimeError('Clear OPENAI_API_KEY first; this step uses Gemini only.')
    source = Path(os.getenv('GADINTEL_STATE_DIR') or r'C:\GAdIntel-Recovery-State') / 'ai_state.json'
    destination = Path.home() / 'GAdIntel-V3-State'
    if source.resolve() == (destination / 'ai_state.json').resolve():
        raise RuntimeError('Migration requires the original V1 recovery state directory, not the V3 directory.')
    limit, fingerprint = prepare_state(source, destination, args.additional_attempts)
    os.environ['GADINTEL_STATE_DIR'] = str(destination)
    os.environ['GADINTEL_MAX_API_ATTEMPTS'] = str(limit)
    os.environ['GADINTEL_PROVIDER'] = 'gemini'
    os.environ['OPENAI_BASE_URL'] = 'https://generativelanguage.googleapis.com/v1beta/openai/'
    from gadintel.ai import AI_CLIENT, USAGE, write_usage_report
    from gadintel.approval_v3 import collect_views
    from gadintel.approval_run_v3 import run_approval_jobs
    from gadintel.data import load_data, load_scored_requests
    requests = load_scored_requests()
    views = collect_views(load_data(), requests)
    result_path = Path.home() / 'GAdIntel-V3-Approval-Results.json'
    print(f'Original state preserved; V3 copy ceiling: {limit}; attempts remaining: {AI_CLIENT.remaining_attempts()}', flush=True)
    report = run_approval_jobs(views, AI_CLIENT, USAGE, checkpoint=result_path, progress=lambda s: print(s, flush=True))
    write_usage_report(len(requests), output_path=destination / 'approval_usage_report.md', force=True)
    print('Rule decisions:', report['status_counts'])
    print('New API attempts:', int(report['new_usage_delta'].get('api_attempts_used', 0)))
    print('Total attempts:', report['usage_at_end']['api_attempts_used'], '/', limit)
    print('Original recovery state unchanged:', 'YES' if hashlib.sha256(source.read_bytes()).hexdigest() == fingerprint else 'NO')
    print('Results:', result_path)
    print('V3 state:', destination)


if __name__ == '__main__':
    main()
