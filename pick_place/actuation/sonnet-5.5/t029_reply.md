HYPOTHESIS: the velocity channel needs rescaling by about 1.4x (the inverse of the 0.71 steady-state speed ratio). Extrapolating it forward in time, which would anticipate the delay, makes the match worse, so a plain lead term is not the way to deal with the delay in this network.

On the matched pairs, v×1.4 with no lead gives the best a7 sign disagreement (0.138 against 0.233) and premature-close fractions of 0.16, 0.07 and 0.09 at 10-25 cm against 0.28, 0.14 and 0.28 originally and 0.17, 0.10 and 0.18 in training. Every tau>0 is worse. The arm discrepancy stays at 0.33 in all rows, and I suspect much of it is just chatter: the intended action in training alternates every step, so raw-action comparison cannot get below that floor. I will compare against the slow intended action instead, the 5-step moving average of the matched training actions around each matched step. I will score the original, v×1.4, the earlier smoothing and acc-reduction variants, and arm output-gain reductions against it. A candidate that is closer to the slow intended action than the original is moving toward the intended behaviour and not just reproducing chatter.

```python
import numpy as np
from scipy.ndimage import uniform_filter1d
# slow intended actions at matched steps: MA5 of recorded TRAIN actions around the matched index
Aslow=[]; Tt_rows=[]; Tr_rows=[]; ep_ids=[]
for i,j,c,ok in pairs:
    Atr_ma=uniform_filter1d(A_trall[i],size=5,axis=0,mode='nearest')
    idx=np.where(ok)[0]
    Aslow.append(Atr_ma[j[idx]]); ep_ids.append(np.full(len(idx),i))
Aslow=np.concatenate(Aslow); ep_ids=np.concatenate(ep_ids)
def slow_metrics(Wc):
    Ae=policy_act(Wc,Tt)
    return (np.abs(Ae[:,:7]-Aslow[:,:7]).mean(), np.abs(Ae[:,7]-Aslow[:,7]).mean(), ((Ae[:,7]>0)!=(Aslow[:,7]>0)).mean(),
            (np.sign(Ae[:,:7])==np.sign(Aslow[:,:7])).mean())
print('reference: intended raw action vs its own slow comp: arm %.3f a7 %.3f'%(np.abs(Aint[:,:7]-Aslow[:,:7]).mean(),np.abs(Aint[:,7]-Aslow[:,7]).mean()))
def gain_arm(Wd,g):
    Wn={k:v.copy() for k,v in Wd.items()}; Wn['W2'][:7]*=g; Wn['b2'][:7]*=g; return Wn
cfgs={}
cfgs['orig']=W
cfgs['v,a x1.4']=remap_inputs(*lead_map(1.4,0.0,None))
cfgs['v x1.4 only']=remap_inputs(*lead_map(1.4,0.0,1.0))
cfgs['v,a x1.4 + avgv']=remap_inputs(*dyn_map(1,1.4,1.4,1))
cfgs['avgv']=remap_inputs(*dyn_map(1,1,1,1))
cfgs['avgv acc x0.5']=remap_inputs(*dyn_map(1,1,.5,1))
cfgs['avgv acc x0.3']=remap_inputs(*dyn_map(1,1,.3,1))
cfgs['v x1.4, acc x0.5']=remap_inputs(*lead_map(1.4,0.0,0.5))
cfgs['v,a x1.4, arm out x0.7']=gain_arm(cfgs['v,a x1.4'],0.7)
cfgs['v,a x1.4, arm out x0.5']=gain_arm(cfgs['v,a x1.4'],0.5)
cfgs['orig, arm out x0.5']=gain_arm(W,0.5)
print(' config                      arm|d slow|  a7|d slow|  a7 sign dis  arm sign agree')
for nm,Wc in cfgs.items():
    a_,b_,c_,d_=slow_metrics(Wc); print(f' {nm:26s}  {a_:.3f}       {b_:.3f}       {c_:.3f}        {d_:.3f}')
```