"""RGB loop in the simulator vs PX4 SITL on the same worlds: counts, per-world agreement, and SITL's own repeatability.
Both sides use the report's rule: a flight above 4 m is not a success (the simulator stops it, SITL needs the trace).
python -m scripts.r21.agree_sitl"""
import json, glob, collections, itertools
from pathlib import Path
from scripts.r19.analyze_devI import label
R='/home/sup/data/diffdodge/runs'
def sitl(d):
    out=collections.defaultdict(dict)
    for f in glob.glob(f'{R}/{d}/results/*.json'):
        r=json.load(open(f))
        for x in (r if isinstance(r,list) else [r]):
            if isinstance(x,dict) and 'system' in x: out[x['system']][x['world_id']]=label(Path(R)/d,x)
    return out
S={'devF':sitl('v10/devF'),'devG':sitl('v10/devG'),'devH':sitl('v10/devH'),'devI':sitl('r19/devI')}
M={('devI','old_gt'):'oracle_x',('devI','new_gt'):'oracle',('devI','old_a05'):'rgb_gauss',('devI','new_a10'):'rgb_ppo',
   ('devF','raw'):'rgb_clean',('devF','d01'):'rgb_bridge',('devF','a10'):'rgb_ppo',('devF','a05'):'rgb_gauss',
   ('devG','raw'):'rgb_clean',('devG','a05'):'rgb_gauss',('devG','a02'):'rgb_ppo',
   ('devH','a05'):'rgb_clean',('devH','tiny'):'rgb_gauss',('devH','tiny05'):'rgb_ppo'}
rows=[]
for l in open(f'{R}/r21/rgb_loop.jsonl'):
    r=json.loads(l); k=(r['set'],r['name'])
    if k not in M or r['n']<80: continue
    s=S[r['set']][M[k]]; w=[i for i in r['per_world'] if i in s]
    a=[r['per_world'][i]=='success' for i in w]; b=[s[i]=='success' for i in w]
    c=lambda v:[sum(x==t for x in v) for t in ('success','collision','timeout')]
    sim=c([r['per_world'][i] for i in w]); st=c([s[i] for i in w]); ag=sum(x==y for x,y in zip(a,b))/len(w)
    pa,pb=sum(a)/len(w),sum(b)/len(w); ch=pa*pb+(1-pa)*(1-pb)
    rows.append((r['set'],r['name'],len(w),sim,st,round(100*(pa-pb),1),round(ag,2),round((ag-ch)/(1-ch),2)))
    print(f"{r['set']} {r['name']:9s} n={len(w):3d} sim S/C/T {sim}  SITL {st}  diff {100*(pa-pb):+.1f} pts  same outcome {ag:.2f} (chance {ch:.2f}, kappa {(ag-ch)/(1-ch):.2f})")
import numpy as np
if rows:
    d=np.array([r[5] for r in rows]); print('mean error %.1f, mean abs %.1f, max abs %.1f points over %d arms'%(d.mean(),np.abs(d).mean(),np.abs(d).max(),len(d)))
    x=np.array([100*r[3][0]/r[2] for r in rows]); y=np.array([100*r[4][0]/r[2] for r in rows]); print('correlation of success rates %.2f'%np.corrcoef(x,y)[0,1])
