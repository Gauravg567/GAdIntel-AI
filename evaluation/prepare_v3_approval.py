"""Preview targeted visual jobs without calling any API or changing recovery state."""
from __future__ import annotations
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'code'))
from gadintel.approval_v3 import collect_views,render,make_batches,batch_input
from gadintel.data import load_data,load_scored_requests


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--metadata-only',action='store_true',help='Count planned jobs without decoding media')
    args=parser.parse_args()
    views=collect_views(load_data(),load_scored_requests())
    if not args.metadata_only:
        for i,v in enumerate(views,1):
            render(v)
            if i%10==0 or i==len(views):print(f'Prepared {i}/{len(views)} views',flush=True)
    batches=make_batches(views)
    errors=[{'view':v.key,'paths':v.paths,'error':v.error} for v in views if v.error]
    print('Cases requiring targeted approval:',len({p[0] for v in views for ps in v.placements.values() for p in ps}))
    print('Candidate placements:',sum(len(ps) for v in views for ps in v.placements.values()))
    print('Distinct rule evaluations:',sum(len(v.tasks) for v in views))
    print('Distinct asset views:',len(views))
    print('Media sheets prepared:',sum(bool(v.image) for v in views))
    print('Media errors:',len(errors))
    print('Planned batched requests:',len(batches),'(excluding retries)')
    print('API calls: 0 (API client not imported)')
    if errors:
        for error in errors:print('MEDIA ERROR:',error)
    manifest={'metadata_only':args.metadata_only,'views':len(views),'batches':len(batches),'errors':errors,
              'batch_details':[{'batch':i,'views':len(b),'tasks':sum(len(v.tasks) for v in b),
                                'images':sum(bool(v.image) for v in b),'payload_bytes':sum(len(x) for x in batch_input(b)[1])} for i,b in enumerate(batches,1)]}
    path=Path.home()/'GAdIntel-V3-Approval-Preflight.json'
    path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('Preflight:',path)

if __name__=='__main__':main()
