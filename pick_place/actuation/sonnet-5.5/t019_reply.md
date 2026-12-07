HYPOTHESIS: the slow target limit cycle is carried by specific input channels. Finding which ones tells me which weights to edit.

The linearised velocity-only loop stays stable for both environments (spectral radius 0.6-0.75), so the large slow oscillation in the target is not explained by the mean velocity feedback alone. It must come from the nonlinear policy, from other inputs such as the positional and gripper channels, or from state-dependent gains. I will test this directly on the recorded target sequences. For each input group I replace its time series by a 13-step moving average, which removes the period-12 oscillation from that channel, and recompute the actions. The group whose smoothing most reduces the slow oscillation of the actions is the one whose oscillating component the policy is using. I will run the same test with a 3-step window on training data for the period-2 chatter.

```python
import numpy as np
from scipy.ndimage import uniform_filter1d
def smooth_group(O, s, win):
    X=O.copy(); X[:,:,s]=uniform_filter1d(O[:,:,s],size=win,axis=1,mode='nearest'); return X
def osc_power(P, win, t0=20, t1=200, dims=range(7)):
    ma=uniform_filter1d(P,size=win,axis=1,mode='nearest'); r=(P-ma)[:,t0:t1][:,:,list(dims)]; return np.sqrt((r**2).mean())
def run(O, win, label, eps=None):
    sel = O if eps is None else O[eps]
    P0=acts(sel)
    print(f'{label}: baseline oscillation power arm {osc_power(P0,win):.3f}  a7 {osc_power(P0,win,dims=[7]):.3f}')
    rows=[]
    for g,s in sl.items():
        P=acts(smooth_group(sel,s,win)); rows.append((g,osc_power(P,win),osc_power(P,win,dims=[7])))
    for g,a_,b_ in sorted(rows,key=lambda r:r[1]): print(f'   smooth {g:16s} arm {a_:.3f}  a7 {b_:.3f}')
    # combos
    for nm,gs in {'joint_vel+acc':['joint_vel','joint_acc'],'vel+acc+gripper vel/pos':['joint_vel','joint_acc','gripper_qvel','gripper_qpos'],'all positional joint':['joint_pos','joint_pos_cos','joint_pos_sin','eef_pos','eef_quat','eef_quat_site','milk_to_eef_pos','milk_to_eef_quat']}.items():
        X=sel.copy()
        for g in gs: X=smooth_group(X,sl[g],win)
        P=acts(X); print(f'   smooth {nm:30s} arm {osc_power(P,win):.3f}  a7 {osc_power(P,win,dims=[7]):.3f}')
good=[3,4,6,7,8,12,17]
run(O_tg,13,'TARGET win13',eps=good)
run(O_trall[:20],3,'TRAIN win3 (chatter)',eps=good)
```