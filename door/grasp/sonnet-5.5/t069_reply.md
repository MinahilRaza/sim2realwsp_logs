HYPOTHESIS: the finger-0 lag in the sweep (s < −0.006 in 30% of target episodes vs 5% of training ones, with delays of up to 80 steps and about 1/3 of those episodes failing) comes from the open command not being sustained before the hand reaches the lever; the target's weaker finger makes the policy's marginal a7 timing fatal.

The lag table is the strongest evidence yet for the target-specific mechanism. The large-lag episodes are 6/20 in the target (including failures 5 and 14, delays in 7, 9, 16) vs 5/100 in training, and the sweep duration grows steeply with lag (median 25 steps for s > −0.005, 37 for −0.01 to −0.02, 80 for s < −0.02). Pooled corr(sweep duration, smin) = −0.70. The trigger time is not what separates them (ep 5 and 7 open earliest, at t ≈ 21), so I suspect the integrator state at arrival, as a7 flaps around zero and the net opening command (c) stays near 0. I'll compute the integrator c at arrival and the net opening time (steps with c ≤ −0.5) before arrival, per episode, and correlate with smin in both environments. If lag episodes are the ones with the least net opening before the hand arrives, the right fix is a decisive, early open command during the approach.

```python
import numpy as np, pandas as pd
def open_prep(O,A,tag):
    cf=integ_post(A); rows=[]
    for e in range(O.shape[0]):
        s=O[e,:,60]+O[e,:,61]; smin=s[35:76].min()
        hx=O[e,:,10]; idx=np.where((hx>=0.015)&(np.arange(500)>20))[0]; ta=idx[0] if len(idx) else 40
        c=cf[e]
        rows.append(dict(env=tag,ep=e,smin=smin,t_arr=ta,c_arr=c[ta],c_min10=c[max(ta-10,0):ta+1].min(),c_mean10=c[ta-10:ta+1].mean(),
                         n_open=(c[:ta+1]<=-0.4).sum(),n_flips=(np.diff(np.sign(A[e,15:ta+15,7]))!=0).sum(),
                         q0_arr=O[e,ta,60],q1_arr=O[e,ta,61],q0_arr10=O[e,min(ta+10,499),60]))
    return pd.DataFrame(rows)
Pt=open_prep(O_tg,A_tg,'target'); Pr=open_prep(tr['obs'],tr['actions'],'train')
P=pd.concat([Pr,Pt]); P['lag']=(P.smin<-0.006)
print(P.groupby(['env','lag'])[['t_arr','c_arr','c_mean10','c_min10','n_open','n_flips','q0_arr','q0_arr10']].mean().round(3))
print('\ncorr(smin, .) pooled:'); 
for c in ['t_arr','c_arr','c_mean10','c_min10','n_open','n_flips']: print('  %-9s %.3f'%(c,np.corrcoef(P.smin,P[c])[0,1]))
print('\nlag episodes detail:'); print(P[P.lag].round(3).to_string())
# time series of c around arrival for lag eps vs typical (target)
cf=integ_post(A_tg)
for e in [5,6,7,9,14,16,0,13]:
    ta=int(Pt.t_arr[e]); print('target ep',e,'c[ta-12..ta+8 step2]',cf[e,ta-12:ta+9:2].round(2),' q0',O_tg[e,ta-12:ta+9:4,60].round(3))
```