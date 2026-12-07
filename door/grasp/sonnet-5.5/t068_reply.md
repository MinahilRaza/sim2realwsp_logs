HYPOTHESIS: the finger-0 lag during the approach (s = q0 + q1 < 0 while the hand is at the lever) is the target-specific cause of the stalls and delayed sweeps, and a stronger, lag-sided correction than a symmetric γ = 0.3 may be needed.

The saved edit A reproduces the intended function exactly. The asymmetry profile confirms the physics: at t = 40–60 the target's finger 0 lags (s = −0.0026 to −0.0030 vs about 0 in training), and from t = 200 on the grasp is pinned (s = +0.026 to +0.035 vs +0.016). Since A is a symmetric linear correction, it can only act weakly on the lag side while correcting the hold side. Before deciding whether the lag side needs more, I'll check how predictive the lag is: per episode, the most negative s during the sweep window t = 35–75, against what happened next (sweep completion time, jam). If the target's jams and delays are exactly the episodes with large negative s, the lag is causal, and I can then weigh a lag-sided strengthening.

```python
import numpy as np, pandas as pd
def lag_table(O,tag,succ):
    rows=[]
    for e in range(O.shape[0]):
        s=O[e,:,60]+O[e,:,61]
        w=slice(35,76); smin=s[w].min(); tmin=35+int(np.argmin(s[w]))
        hx=O[e,:,10]
        idx=np.where((hx>=0.015)&(np.arange(500)>20))[0]; ts=idx[0] if len(idx) else -1
        passed=np.where((hx<-0.003)&(np.arange(500)>ts))[0] if ts>=0 else []
        tp=passed[0] if len(passed) else -1
        h=O[e,:,6]; t30=int(np.argmax(h>0.3)) if (h>0.3).any() else -1
        rows.append(dict(env=tag,ep=e,smin=smin,tmin=tmin,t_arrive=ts,t_pass=tp,sweep=(tp-ts) if tp>=0 else 999,t_open=t30,succ=int(succ[e])))
    return pd.DataFrame(rows)
Ttg=lag_table(O_tg,'target',tg['success']); Ttr=lag_table(tr['obs'],'train',tr['success'])
print(Ttg.round(4).to_string())
print('\nTRAIN100 smin quantiles',np.quantile(Ttr.smin,[0.02,0.1,0.25,0.5,0.75,0.9]).round(4),'  target',np.quantile(Ttg.smin,[0.1,0.25,0.5,0.75,0.9]).round(4))
for thr in [-0.006,-0.01,-0.015]:
    a=(Ttr.smin<thr); b=(Ttg.smin<thr)
    print('smin<%.3f : train frac %.2f (n=%d, fail among them %d) | target frac %.2f (n=%d, fail among them %d)'%(thr,a.mean(),a.sum(),(Ttr.succ[a]==0).sum(),b.mean(),b.sum(),(Ttg.succ[b]==0).sum()))
# sweep duration vs smin in train+target pooled
D=pd.concat([Ttr,Ttg]); D=D[(D.sweep<900)]
print('pooled corr(sweep duration, smin) = %.3f ; corr(t_open, smin)= %.3f'%(np.corrcoef(D.sweep,D.smin)[0,1],np.corrcoef(D[D.t_open>0].t_open,D[D.t_open>0].smin)[0,1]))
print('sweep duration (median) by smin bin:'); D['bin']=pd.cut(D.smin,[-0.1,-0.02,-0.01,-0.005,-0.002,0.01]); print(D.groupby('bin').sweep.agg(['count','median','mean']).round(1))
```