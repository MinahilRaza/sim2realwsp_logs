HYPOTHESIS: The target gripper's command integrator ramps ~5x slower than in training. The policy's grasp-close and release-open commands are timed for the fast ramp, so at grasp the fingers reach the carton ~5-10 steps too late and at release they free it ~10 steps too late.

Run 37 quantifies grasp-side anticipation. With no offset, the policy's gap set point while the fingers pass the carton-top region (offset z 0.07-0.09) has median 0.078, then 0.070 at z 0.055-0.07. An offset of +0.5 lowers these to 0.069 and 0.061, about 0.009 narrower, worth ~4-5 steps of target closing. An offset of +1 would pre-close below the carton diagonal (~0.062) before the fingers pass its top, which is unsafe. So Δ ≈ +0.5 near the carton is the safe range, but its real benefit depends on how the slow gripper follows the commands. To predict that offline I need a quantitative gripper model. I'll fit an integrator model to the first 60 steps of every episode in both environments (fingers free, initial gap 0.0416 ↔ integrator state 0). The integrator state moves by r·sign(a7) per step, its target gap is 0.04·(1 − state), and the fingers follow with lag α. If the fitted r is ~0.25 for training and ~0.05 for the target with good fit quality, the slow-ramp diagnosis is confirmed and I can replay recorded approaches with edited gripper commands.

```python
from scipy.optimize import minimize
def grip_model(a7seq, gap0, r, alpha, n):
    ca=1-gap0/0.04; gap=gap0; out=[gap]
    for t in range(n-1):
        ca=np.clip(ca + r*np.sign(a7seq[t]), -1, 1)
        tgt=0.04*(1-ca)
        gap = gap + alpha*(tgt-gap)
        out.append(gap)
    return np.array(out)
def fit_env(o, a, n=60):
    gaps=o[:,:n,60]-o[:,:n,61]
    def loss(p):
        r,al=p
        if r<=0 or al<=0 or al>1.5: return 1e3
        return np.mean([(grip_model(a[e,:n,7], gaps[e,0], r, al, n)-gaps[e])**2 for e in range(o.shape[0])])
    best=min([minimize(loss,[r0,a0],method='Nelder-Mead') for r0 in [0.05,0.2] for a0 in [0.3,0.8]], key=lambda z:z.fun)
    return best.x, np.sqrt(best.fun)
for nm,(o,a) in {'train':(tr['obs'],tr['actions']), 'target':(obs_t,act_t)}.items():
    p,rm=fit_env(o,a); print(nm,'fitted r (ramp/step) %.4f alpha %.3f rmse gap %.5f'%(p[0],p[1],rm))
```