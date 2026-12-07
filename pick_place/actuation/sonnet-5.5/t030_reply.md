HYPOTHESIS: the failures are dominated by the a7 (gripper) command oscillating, since the gripper integrates the sign of a7. Episodes 1, 9 and 10 grasp but chatter and never lift, 2 and 16 knock the carton over, and 13 releases early. The arm itself is slower but not the main failure.

The slow-intended-action comparison shows only a7 improves with the velocity rescale (a7 sign disagreement 0.231 to 0.139). The arm discrepancy stays at about 0.30 for every variant, so it is dominated by matching noise and does not discriminate between candidates. To understand how a7 is computed, I will decompose its pre-clip value in a training episode, with ablations of each group (velocity, acceleration, finger velocity, finger width, positions). The aim is to see what keeps a7 positive after a grasp (the latch) and what turns it negative before the grasp, and which of those terms the target's slower and delayed dynamics distorts.

```python
import numpy as np
def a7_pre(Wd,O): return policy_forward(Wd,O.reshape(-1,64))[5][:,7].reshape(O.shape[:-1])
groups_a7={'vel':list(range(35,42)),'acc':list(range(42,49)),'gqvel':[62,63],'gqpos':[60,61],'m2e':list(range(0,7)),'milk':list(range(7,14)),'jpos':list(range(14,35)),'eef':list(range(49,60))}
def decomp(O,ep,t0,t1,step,tag):
    o=O[ep,t0:t1:step]; full=a7_pre(W,o)
    cols=[]
    for g,c in groups_a7.items():
        X=o.copy(); X[:,c]=OBS_MEAN[c]; cols.append(full-a7_pre(W,X))   # contribution of group to full (via ablation)
    print(tag,f'ep{ep}: t, a7pre, then ablation contribution of vel acc gqvel gqpos m2e milk jpos eef; width')
    for k,t in enumerate(range(t0,t1,step)):
        print(f' {t:3d} {full[k]:+.2f} | '+' '.join(f'{cols[i][k]:+.2f}' for i in range(len(cols)))+f' | w={o[k,60]-o[k,61]:.3f} dist={np.linalg.norm(o[k,49:52]-o[k,7:10]):.3f}')
decomp(O_trall,0,60,110,2,'TRAIN')
decomp(O_tg,0,90,140,2,'TARGET')
```