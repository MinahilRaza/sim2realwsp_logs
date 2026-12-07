HYPOTHESIS: The cube-position observation in the target carries a bias (≈ +1 cm in x) plus per-step noise (≈ 3 mm). Through the policy's high gain on cube_pos/g2c this produces mis-aimed grasps (fingers closing on an edge: gq ≈ 0.007 instead of 0.021 in eps 0 and 10) and noisy gripper commands that open the hand (a7 < 0 in eps 11, 18).

Run 6 showed the step-to-step alternation during the hold is normal policy behaviour: training has lag-1 action autocorrelation of −0.85 and −0.91 on joints 0 and 2, so it is not target-specific. During the approach (steps 0–80), however, the target's actions jitter 3–5× more than training (mean |Δa| on joint 2: 0.68 vs 0.13; gripper: 0.26 vs 0.06), consistent with noise in the cube inputs. The held g2c_x mean is −0.003 in the target vs −0.007 in training, which neither proves nor disproves the bias. To separate "sensor bias" from "cube physically moved", I'll use the reward. It is computed from the true simulator state (reach = 1 − tanh(10·d_true)), so inverting it on non-lifted, non-grasp steps gives the true gripper-to-cube distance. I'll first check that the formula reproduces the training rewards from the observed g2c. Then I'll fit the offset b such that |obs_g2c − b| ≈ d_true in the target. A fitted b ≈ (+0.01, 0, 0) with residual scatter matching ~3 mm noise would confirm an observation-only bias; b ≈ 0 would mean the cube really moved.

```python
from scipy.optimize import least_squares
def true_d_from_reward(r, grasp=0.0):
    v = r*2.25 - grasp
    return np.arctanh(np.clip(1-v, -0.999999, 0.999999))/10
# training check: non-lifted steps
for name,D in [('train',tr),('target',tg)]:
    o=D['obs']; r=D['rewards']; iss=D['is_success'].astype(bool)
    dobs = np.linalg.norm(o[:,:,g2c],axis=2)
    # reward is computed after step -> uses obs at t+1
    m = ~iss[:,:-1]
    r_t = r[:,:-1][m]; dnext = dobs[:,1:][m]
    pred0 = (1-np.tanh(10*dnext))/2.25; pred1 = pred0+0.25/2.25
    err0 = np.abs(r_t-pred0); err1=np.abs(r_t-pred1)
    print(name, 'frac match no-grasp', (err0<1e-3).mean().round(3), 'match grasp', (err1<1e-3).mean().round(3), 'median min err', np.median(np.minimum(err0,err1)))
```