"""Validate model-derived clearance against current source records before planning.

A model's verdict is not sufficient when deterministic signed conditions conflict.
The unchanged approval report is a run artifact, never a table of desired allocations.
"""
from __future__ import annotations

from collections import Counter
import re
import unicodedata
from typing import Any

from .approval_v3 import collect_views, extract_rule, IMAGE_SUFFIXES
from pathlib import Path


def _text_rule(task: dict, paths: tuple[str, ...]) -> tuple[str, str] | None:
    """Independently resolve explicit copy/CTA/attachment-only rules, without a model."""
    rule = task['rule'].casefold()
    copy = task['copy'].casefold()
    cta = task['cta'].strip().casefold()
    if 'only the english body copy' in rule or 'in telugu body copy' in rule:
        letters = [ch for ch in task['copy'] if ch.isalpha()]
        telugu = any('\u0c00' <= ch <= '\u0c7f' for ch in letters)
        latin = bool(letters) and all('LATIN' in unicodedata.name(ch, '') for ch in letters)
        if 'in telugu body copy' in rule:
            ok = telugu
            detail = 'Body copy contains Telugu-script letters.' if ok else 'Body copy lacks Telugu-script letters.'
        else:
            ok = latin and bool(re.search(r'\b(?:the|your|you|in|and|to|for)\b', copy))
            detail = 'Body copy is English wording in Latin script.' if ok else 'Body copy does not establish the required English wording.'
        return ('approved' if ok else 'rejected', detail)
    if 'caption-only placement' in rule and 'pickup-time promise' in rule and 'install now' in rule:
        ok = not paths and cta == 'install now' and bool(re.search(r'\bpickup[- ]time\b', copy)) and bool(re.search(r'\b(?:choose|select|schedule|pick)\b', copy))
        return ('approved' if ok else 'rejected', f'Attachment count={len(paths)}; CTA={task["cta"]!r}; pickup-time choice in copy={bool(re.search(r"pickup[- ]time", copy))}.')
    if 'scheduled-post preview wording with checklist' in rule:
        ok = bool(re.search(r'scheduled[- ]post preview', copy)) and 'checklist' in copy
        return ('approved' if ok else 'rejected', 'Scheduled-post preview and checklist wording ' + ('both present.' if ok else 'not both present.'))
    if 'calendar-first text proof with no checklist' in rule:
        ok = 'calendar' in copy and 'checklist' not in copy
        return ('approved' if ok else 'rejected', 'Calendar wording with no checklist ' + ('present.' if ok else 'not established.'))
    if 'consideration page uses learn more' in rule and 'exact electric trim fits a route' in rule:
        ok = cta == 'learn more' and 'electric' in copy and 'route' in copy and '?' in copy
        return ('approved' if ok else 'rejected', f'CTA={task["cta"]!r}; route/electric-trim question in caption={"electric" in copy and "route" in copy and "?" in copy}. Signed rule permits the generic image title.')
    return None


def _panel_valid(panel: Any, view) -> bool:
    if not isinstance(panel, dict) or panel.get('path') not in view.paths:
        return False
    if not isinstance(panel.get('panel'), str) or not re.fullmatch(r'P[1-9][0-9]*', panel['panel']):
        return False
    path = panel['path']
    if Path(path).suffix.lower() in IMAGE_SUFFIXES:
        card = panel.get('card')
        return (isinstance(card, int) and 1 <= card <= len(view.paths) and view.paths[card-1] == path
                and panel.get('crop_top_pct') == view.crop_pct)
    t, duration = panel.get('timestamp_ms'), panel.get('duration_ms')
    return (isinstance(t, int) and isinstance(duration, int) and 0 <= t < duration
            and (not view.intervals or any(a <= t < b for a,b in view.intervals)))


def verified_index(data, requests, report: dict) -> tuple[dict, dict]:
    """Rebind every response to a freshly derived task, placement and evidence scope.

    Checks report provenance/structure, not independent image truth. The runtime
    should reproduce the report from exact model-cache replay or live calls.
    """
    if report.get('format') != 'gadintel-v3-approval-results-v1' or report.get('complete') is not True:
        raise ValueError('Incomplete or unsupported approval report')
    views = collect_views(data, requests)
    raw = report.get('decisions', {})
    expected = {tid for view in views for tid in view.tasks}
    if set(raw) != expected:
        raise ValueError('Approval task IDs differ from current dataset/rule plan')
    batches = {b['batch']:b for b in report.get('batches',[])}
    index = {}; counts=Counter(); changes=Counter()
    for view in views:
        for tid,task in view.tasks.items():
            d = raw[tid]
            if (d.get('view_key') != view.key or d.get('rule') != task['rule'] or
                sorted(map(tuple,d.get('placements',[]))) != sorted(view.placements[tid]) or
                sorted(d.get('sources',[])) != sorted(view.source_ids[tid])):
                raise ValueError(f'Approval binding differs for task {tid}')
            batch = batches.get(d.get('batch'),{})
            status = d.get('status'); reason = d.get('reason',''); detail = d.get('observed_detail','')
            panels = d.get('panels',[])
            valid_batch = (batch.get('success') is True and tid in batch.get('task_ids',[]) and view.key in batch.get('view_keys',[])
                           and d.get('provider') == batch.get('provider') and d.get('model') == batch.get('model'))
            visual = bool(valid_batch and batch.get('visual_success') is True and d.get('visual_inspection') is True and panels
                          and all(_panel_valid(p,view) for p in panels))
            basis = 'render_model'
            explicit = _text_rule(task,view.paths)
            if explicit is not None:
                status,reason = explicit; detail = f"Copy: {task['copy']} | CTA: {task['cta']}"
                visual=False; panels=[]; basis='signed_text_rule'
            elif not valid_batch or status not in {'approved','rejected','unknown'} or not isinstance(reason,str) or not reason.strip():
                status='unknown'; reason='No valid task-bound model response.';detail='';visual=False;panels=[]
            elif status=='approved' and (not visual or not isinstance(detail,str) or not detail.strip()):
                status='unknown';reason='Required task-specific visual observation is not established.'
            # A crop approval requires evidence about the address, not a statement
            # that the crop exists or an assumption about audience language.
            if status=='approved' and basis=='render_model' and view.crop_pct is not None and 'address' in task['rule'].lower():
                if not re.search(r'\b(?:address|location|store|parlour)\b',detail,re.I) or not re.search(r'\b(?:address|location)\b',detail,re.I):
                    status='unknown';reason='Cropped render needs an explicit observation of visible address or absence of another address.'
            if not visual: panels=[]
            record = dict(task_id=tid,status=status,reason=reason,observed_detail=detail,panels=panels,
                          visual_inspection=visual,basis=basis,rule=task['rule'],sources=view.source_ids[tid],
                          view_key=view.key,model=d.get('model'),provider=d.get('provider'),batch=d.get('batch'),
                          model_status=d.get('status'),model_reason=d.get('reason'),
                          prompt_sha256=batch.get('prompt_sha256'),image_sha256=batch.get('image_sha256',[]))
            counts[status]+=1
            if status!=d.get('status'):changes[f'{d.get("status")} -> {status}']+=1
            for placement in view.placements[tid]:
                if placement in index:raise ValueError(f'Duplicate clearance for {placement}')
                index[placement]=record
    return index, {'rule_status_counts':dict(counts),'status_changes':dict(changes),'placements':len(index)}


def apply_approval(req: dict, candidates: list[dict], index: dict) -> None:
    """Apply eligibility before the optimizer; never bypass quantitative guardrails."""
    for cand in candidates:
        rule=extract_rule(req,cand)
        if not rule:continue
        key=(req['case_id'],cand['ad_variant_id'],cand['scope']['scope_id'])
        result=index.get(key)
        if result is None:
            result=dict(status='unknown',reason='No matching clearance was established for this placement.',basis='unavailable',rule=rule,sources=[],panels=[],visual_inspection=False,observed_detail='')
        cand['approval_v3']=result
        # Supersede the old keyword-only creative cue; retain the separate audit.
        audit=cand.get('extra_audit')
        audit_ok=audit is None or (audit.get('status')=='confirmed' and audit.get('meets_limit') is True)
        cand['placement_ok']=result['status']=='approved' and audit_ok


def approval_annotations(candidates: list[dict], allocations: list[dict]) -> tuple[list[dict],str]:
    """Cite authentic limit/ad/segment IDs and explain each current clearance."""
    refs=[]; notes=[]
    for c in candidates:
        a=c.get('approval_v3')
        if not a:continue
        ad=c['ad_variant_id'];scope=c['scope']['scope_id']
        detail=f"{ad} / {scope}: current clearance {a['status']} ({a['basis']}). {a['reason']}"
        if a.get('visual_inspection') and a.get('status') in {'approved','rejected'}:
            panel_text='; '.join(p['path']+(f" at {p['timestamp_ms']} ms" if 'timestamp_ms' in p else (f" card {p['card']}" if 'card' in p else '')) for p in a['panels'])
            detail+=f" Observed: {a['observed_detail']}. Sampled render: {panel_text}."
        elif a.get('basis')=='signed_text_rule':detail+=f" {a['observed_detail']}"
        refs.append({'source_id':ad,'detail':detail})
        for sid in a.get('sources',[]):
            refs.append({'source_id':sid,'detail':f'{ad} / {scope} clearance condition or served-render evidence; status={a["status"]}.'})
        notes.append(detail)
    return refs,' '.join(notes)
