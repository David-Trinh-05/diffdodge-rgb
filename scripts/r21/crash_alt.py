import json,glob,numpy as np
R='/home/sup/data/diffdodge/runs/r19/devI/'
name={'oracle_x':'he cu  + do sau that','oracle':'he moi + do sau that','rgb_gauss':'he cu  + RGB','rgb_ppo':'he moi + RGB'}
for arm in ('oracle_x','oracle','rgb_gauss','rgb_ppo'):
    lo=hi=0.0; clo=chi=0; n=0; share=[]
    for f in sorted(glob.glob(R+f'results/*__{arm}.json')):
        r=json.load(open(f)); T=[json.loads(l) for l in open(R+r['run_dir']+'/trace.jsonl')]
        T=[t for t in T if t['mode']=='policy']
        if len(T)<10: continue
        n+=1; z=np.array([t['p_gt'][2] for t in T]); ts=np.array([t['t_sim'] for t in T]); dt=np.diff(ts,append=ts[-1]).clip(0,.2)
        lo+=dt[z<=3].sum(); hi+=dt[z>3].sum(); share.append(dt[z>3].sum()/dt.sum())
        if r['outcome']=='collision':
            if z[-30:].max()>3: chi+=1
            else: clo+=1
    print(f"{name[arm]:22s} flights {n}; time above 3 m {hi/(hi+lo):.3f}; crashes within 1 s of being above 3 m {chi}/{chi+clo}; per 100 s: below {100*clo/lo:.2f}, above {100*chi/max(hi,1e-9):.2f}")
