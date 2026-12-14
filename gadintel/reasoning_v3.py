"""Request-specific quantitative checks and benchmark evidence; no API calls."""
from __future__ import annotations
import re
from decimal import Decimal, ROUND_FLOOR
from .data import parse_date
from .metrics import latest_report, compute_outcome_evidence


def apply_bounded_audit(req, data, candidates):
    """Authorize a conservative bound only on an explicit fixed-cohort handoff.

    The historical pending observation remains pending in the bound metadata.
    No hypothetical numerator is represented as a measured count.
    """
    q=req['question'];low=q.lower()
    if not ('worst-case rate' in low and 'denominator stays' in low and 'at most one misroute' in low and req['secondary_operator']=='<='):
        return ''
    m=re.search(r'fixed (\d+)-checkout cohort:\s*(\d+) have been adjudicated and (\d+|one|two|three|four|five) are unresolved',q,re.I)
    n=re.search(r'records (\d+) misroutes',q,re.I);den=re.search(r'denominator stays (\d+)',q,re.I)
    if not (m and n and den):return 'Worst-case audit could not be established from the handoff; retain ordinary settled-data policy.'
    size,done=int(m[1]),int(m[2]);unresolved=int(m[3]) if m[3].isdigit() else {'one':1,'two':2,'three':3,'four':4,'five':5}[m[3].lower()]; observed=int(n[1])
    if size<=0 or done+unresolved!=size or int(den[1])!=size or not 0<=observed<=done:return 'Inconsistent fixed-cohort audit; no bounded authorization.'
    matched=[]
    for c in candidates:
        if c['secondary']['status']!='pending':continue
        ids=c['secondary']['report_ids']
        if len(ids)!=1:continue
        row=data.secondary_by_id.get(ids[0],{})
        if row.get('denominator')==size and row.get('numerator') is None and row.get('metric')==req['secondary_metric']:
            matched.append(c)
    if len(matched)!=1:return 'No unique pending audit snapshot matches the fixed denominator; no bounded authorization.'
    c=matched[0];limit=Decimal(str(req['secondary_limit_pct']));worst=observed+unresolved
    passed=Decimal(worst)*100<=limit*size
    tolerable=int((limit*size/100).to_integral_value(rounding=ROUND_FLOOR))-observed
    bound={'cohort':size,'adjudicated':done,'unresolved':unresolved,'observed_misroutes':observed,
           'best_pct':100*observed/size,'worst_pct':100*worst/size,'additional_misroutes_tolerated':tolerable,
           'historical_status':'pending','authorized':passed,'report_id':c['secondary']['report_ids'][0]}
    c['audit_bound']=bound
    c['secondary']=dict(c['secondary'],status='projected',value=bound['worst_pct'],meets_limit=passed,numerator=None,denominator=size)
    return (f" Fixed-cohort audit for {c['ad_variant_id']} ({bound['report_id']}): {observed}/{done} adjudicated, {unresolved} unresolved of {size}. "
            f"Best rate {bound['best_pct']:.2f}%, worst {bound['worst_pct']:.2f}% against {limit}%; maximum additional misroutes tolerable {tolerable}. "
            +('The explicit worst-case authorization passes without assuming another report.' if passed else 'The worst-case authorization fails; hold this option unless reconciled evidence proves at most the tolerable number of additional misroutes.'))


def annotate_benchmark(req,data,candidates):
    match=re.search(r'Use (delivery_\d+) as the reference extract',req['question'],re.I)
    if not match:return [],''
    did=match[1];d=data.delivery_by_id.get(did);as_of=req['as_of_date']
    if not d or not parse_date(d.get('delivery_date')) or parse_date(d['delivery_date'])>as_of:return [],' The named benchmark is not available by the cutoff.'
    ad=data.ads.get(d['ad_id'],{});scope=data.scope_by_id.get(d['scope_id'],{});refs=[]
    def add(sid,detail):
        if sid:refs.append({'source_id':sid,'detail':detail})
    add(did,f"Named benchmark: {d['spend_usd']} USD; {d['impressions']} impressions, {d['clicks']} clicks, {d['interactions']} interactions; delivery {d['delivery_date']}.")
    add(d['ad_id'],f"Reference creative ({ad.get('ad_source')}): {ad.get('ad_copy')} | CTA: {ad.get('cta')}")
    add(d['scope_id'],f"Reference delivery dimensions: {scope.get('region')}, {scope.get('audience')}, {scope.get('channel')}, {scope.get('language')}, {scope.get('os')}.")
    notes=[f"Reference {did} ({ad.get('brand')}): {d['impressions']} impressions, {d['clicks']} clicks, {d['interactions']} interactions, ${d['spend_usd']} spend."]
    latest={}
    for event in {r['event'] for r in data.outcomes_by_delivery.get(did,[])}:
        rr=latest_report([r for r in data.outcomes_by_delivery[did] if r['event']==event],as_of)
        if rr:latest[event]=rr;add(rr['report_id'],f"Reference {event}: count={rr['count']}; {rr['measurement_definition']}")
    for event,field,label in [('outbound_click','clicks','CTR'),('engagement_interaction','interactions','interaction rate')]:
        rr=latest.get(event)
        if rr and rr['count'] is not None and d['impressions']>0:
            notes.append(f"{label}={rr['count']}/{d['impressions']}={100*rr['count']/d['impressions']:.2f}% (separate denominators/definitions).")
    outcome=compute_outcome_evidence(req,data,[did],as_of)
    if outcome['status']!='confirmed' or not outcome['qualifying_outcomes']:
        notes.append(f"No settled comparable count for {req['success_event']}; this is not a qualifying-outcome cost benchmark.")
    else:notes.append(f"Matching event name has {outcome['qualifying_outcomes']} settled outcomes, ${outcome['spend_usd']/outcome['qualifying_outcomes']:.2f} per outcome; verify its definition and guardrail before comparing client efficiency.")
    dims=('country','region','audience','platform','channel','device','os','language','age_band')
    compatible=any(all(scope.get(k)==c['scope_row'].get(k) for k in dims) for c in candidates)
    notes.append('Delivery dimensions match at least one client candidate.' if compatible else 'No exact match across audience, market, placement, device, language and age; do not transfer the rate as a client target.')
    if ad.get('ad_source')=='peer':notes.append('Peer performance is not a rollout allocation; use the copy/CTA as a test hypothesis only after matching event definition and reporting window.')
    return refs,' '+' '.join(notes)


def conditional_target(req,candidates):
    m=re.search(r'follow-up creative test for (ad_\d+) only if the current cohort has a settled count of zero',req['question'],re.I)
    if not m:return False,None
    matches=[c for c in candidates if c['ad_variant_id']==m[1]]
    ok=bool(matches) and all(c['outcome_status']=='confirmed' and c['qualifying_outcomes']==0 for c in matches)
    return True,matches[0] if ok else None
