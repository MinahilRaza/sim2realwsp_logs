HYPOTHESIS: The oscillation comes from instantaneous velocity feedback meeting about 50 ms of extra lag; the remaining static error is largely the arm counting on body motion that never happens.

Compensating the commanded-but-unexecuted body displacement inside the err5 reading removes the z bias on new goals (-2.2 cm to about 0 at gain 0.1). It also gives goals 1-3 large margins (errors of 1-2 cm instead of 3-4 cm), while gain 0.2 clearly over-compensates. A constant virtual goal 1.5 cm lower also helps, but it hurts library goals that need no correction (90th percentile 4.7 cm against 3.7 cm). Before adopting either, I will stress both on a second set of new goals with chained start poses (each goal starting where the previous one settled, like the real runs), in both surrogates, with friction and extra latency, and with body clearance counted.

```python
rng7=np.random.default_rng(7)
G2=random_goals(0) if False else None
def random_goals2(n, rng):
    out=[]
    while len(out)<n:
        q=rng.uniform([-2.0,-2.7,0.3,-1.5,-1.3,-1.5],[2.0,-0.3,2.7,1.5,1.3,1.5], size=(4000,6))
        p=fk_batch(np.c_[q,np.zeros(len(q))])
        r=np.linalg.norm(p-sh,axis=1)
        ok=((np.abs(p[:,0])>0.6)|(np.abs(p[:,1])>0.35)|(p[:,2]>0.25))&(p[:,2]>-0.3)&(p[:,2]<0.7)&(p[:,0]>0.3)&(r<0.9)
        out+=list(p[ok][:n-len(out)])
    return np.array(out)
Gm=random_goals2(150, rng7)   # new goals within 0.9 m of the shoulder
def chain_eval(W, env, goals_seq, start_rows, seg_steps=None, **kw):
    # goals_seq: [L, B, 3]; each goal starts where the previous one left the arm
    B=len(start_rows); cur={k:v[start_rows].copy() for k,v in init_tr.items()}
    S=[]; C=[]; Dm=[]
    for L in range(len(goals_seq)):
        cur['tgt']=goals_seq[L]
        if env=='tg':
            o=sim_tg2(W, init=cur, idx=np.arange(B), **kw); sc=score_t(o); w=(o['TM']>7.0)&(o['TM']<=8.0)
            k_end=np.where(o['TM']<=8.0)[0][-1]
        else:
            o=simulate_tr(W, init=cur, idx=np.arange(B), **kw); sc=score_tr(o); w=slice(350,400); k_end=399
        c,_=clearance(o['Q'][:k_end+1]); S.append(sc); C.append(c); Dm.append(o['D'][w].mean(0))
        q=o['Q'][k_end]; cur['q']=q.copy(); cur['qd']=o['V'][k_end].copy(); cur['rq']=q.copy(); cur['rv']=np.zeros((B,6)); cur['des']=q.copy()
        cur['ah']=np.tile(o['A'][k_end][:,None],(1,10,1))
    return np.array(S), np.array(C), np.array(Dm)
goals_seq=Gm[rng7.permutation(150)].reshape(3,50,3)
starts=rng7.integers(0,100,50)
four=np.array([tg['obs'][i,0,OBS_FIELDS['hist5_target_b']] for i in range(4)],float)
four_seq=np.stack([np.stack([four[(L+s)%4] for s in range(4)]) for L in range(8)])  # four chains starting at different goals
def summary(W,label,**kw):
    line=f"{label:28s}"
    for env in ('tg','trn'):
        S,C,Dm=chain_eval(W,env,goals_seq,starts)
        line+=f" | {env}: new-chain {S.sum():3d}/150 safe {(S&(C>-0.035)).sum():3d} medd {np.median(Dm):.3f}"
        S4,C4,D4=chain_eval(W,env,four_seq,np.zeros(4,int))
        gid=np.array([[(L+s)%4 for s in range(4)] for L in range(8)])
        line+=f" 4g {[int(S4[gid==g].sum()) for g in range(4)]} d {np.round([D4[gid==g].mean() for g in range(4)],3)}"
    print(line)
K = {'orig':W0orig,'K0 D':Dw,'K1 D+err1.3':E13,'K2 +bodycomp0.07':edit_bodycomp(E13,0.07),'K3 +vgoal-0.015':edit_vgoal(E13,(0,0,-0.015)),
     'K4 D+err1.5+bodycomp0.07':edit_bodycomp(E15,0.07),'K5 D+err1.5+vgoal-0.015':edit_vgoal(E15,(0,0,-0.015))}
for k,W in K.items():
    summary(W,k)
```