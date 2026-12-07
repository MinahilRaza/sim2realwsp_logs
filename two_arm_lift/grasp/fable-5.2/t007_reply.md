HYPOTHESIS: In the target environment robot0's gripper set-point slews at half rate (0.1 instead of 0.2 per step); robot0's fingers therefore close later relative to the arms' lift motion, giving a late, poor or missing grasp of handle0 that later slips.

In seed 73 the target episode reaches the fully-closed command only 4 steps later than training (step 50 vs 46), but the lift is already under way: grasp0 is not established until step 60, the finger gap settles at 21.4 mm instead of 24.7 mm (a different, worse grip), and grasp0 is lost again from step 80 while the pot still rises. So a small closing delay at the moment the lift begins is enough to yield a bad grip. I now want the picture across all 20 target episodes and their training twins: when the close command starts, when c0 reaches +1, when the arm starts rising, the finger gap during hold, and how the pot height and tilt evolve to the end. This tells me whether failures are all of this "lift before clamp" type or whether there are other mechanisms (e.g. re-open/re-close cycles that now take twice as long).

```python
from scipy.spatial.transform import Rotation as R
def tilt_deg(q):  # q xyzw
    r=R.from_quat(q.reshape(-1,4)); z=r.apply(np.array([0,0,1.0])); return np.degrees(np.arccos(np.clip(z[:,2],-1,1))).reshape(q.shape[:-1])
tilt_tr=tilt_deg(obs_tr[:,:,3:7]); tilt_tg=tilt_deg(obs_tg[:,:,3:7])
def summ(O,A,P,c0,c1,tilt,e):
    potz=O[e,:,2]; z0=potz[0]
    first_close0 = int(np.argmax(c0[e]>-1+1e-6)) # first step command leaves fully-open
    # first step where c0 reaches +1
    full0 = int(np.argmax(c0[e]>=1-1e-6)) if (c0[e]>=1-1e-6).any() else -1
    full1 = int(np.argmax(c1[e]>=1-1e-6)) if (c1[e]>=1-1e-6).any() else -1
    lift = int(np.argmax(potz>z0+0.005)) if (potz>z0+0.005).any() else -1
    g0frac = P[e,100:,2].mean(); g1frac=P[e,100:,3].mean()
    return dict(full0=full0, full1=full1, lift5mm=lift, g0frac=round(g0frac,2), g1frac=round(g1frac,2), potz_max=round(potz.max()-z0,3), potz_end=round(potz[-1]-z0,3), tilt_end=round(tilt[e,-1],1), tilt_max=round(tilt[e].max(),1),
                gap0_end=round((O[e,-1,65]-O[e,-1,66])*1000,1), gap1_end=round((O[e,-1,115]-O[e,-1,116])*1000,1), c0min_after=round(c0[e,full0:].min() if full0>=0 else np.nan,1), nflip0=int((np.diff(np.sign(A[e,:,7]))!=0).sum()))
rows=[]
for e in range(20):
    s=seeds[e]
    a=summ(obs_tr,act_tr,ph_tr,c0_tr,c1_tr,tilt_tr,s); b=summ(obs_tg,act_tg,ph_tg,c0_tg,c1_tg,tilt_tg,e)
    rows.append(dict(seed=s, env='train', succ=int(tr['success'][s]), **a)); rows.append(dict(seed=s, env='target', succ=int(tg['success'][e]), **b))
pd.set_option('display.width',250)
print(pd.DataFrame(rows).to_string())
```