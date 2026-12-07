HYPOTHESIS: The target gripper's command ramp is about 3x slower. When the policy commands open, the fingers take about 20 steps to open instead of 7. The policy also issues its open command later along the carry path. Together these make the carton drop outside the compartment (seeds 4 and 17). The no-grasp failures come from the same slow ramp: closing fingers read as already stopped.

Run 40 showed that in both dropped episodes the target policy commands open much later along the carry path than in training. In seed 4, training starts at x=0.09, y=0.06 and target at x=-0.02, y=0.14; in seed 17, training starts at x=0.09, y=0.07 and target at x=-0.04, y=0.14. The 20-step dead time then carries the hand to x of about -0.17, outside the compartment's x ≥ -0.095 bound. Fix A recalibrates the finger-velocity sensor. That should not help here, because the fingers are stationary during carry. So I need to find what drives the open command (a7) during carry and why it fires late in the target.

Next I will measure release timing and location across all train and target episodes. I will check whether Fix A changes a7 in carry states. I will also run feature-group swaps: training state at its release onset into the matched target state. These show which inputs delay the open command. If one group (e.g. eef/milk position, joint velocity, gripper width) flips a7 negative when swapped, that localises the release trigger. If release onset in target is consistently later on the path, an anticipation edit on that pathway is justified.

```python
import numpy as np, pandas as pd
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
Wo = {n: load_original(n) for n in NAMES}
Wc = current_weights()
def acts(W, obs):
    return policy_forward(W, obs.reshape(-1,64))[-1].reshape(obs.shape[:-1]+(8,))
F = OBS_FIELDS
seeds_tg = tg['seed']
def release_info(d, e):
    obs = d['obs'][e]; a = d['actions'][e]; ph = d['phases'][e]
    g = obs[:,60]-obs[:,61] if False else obs[:,60]  # finger 1 pos
    # carry onset
    c = np.where(ph[:,3])[0]
    if len(c)==0: return None
    t0 = c[0]
    # first step after carry onset with a7<0
    r = np.where(a[t0:,7]<0)[0]
    if len(r)==0: return (t0,None)
    tr_ = t0+r[0]
    mp = obs[tr_,7:10]
    # opening start: gripper_qpos width increases by >2mm after tr_
    w = obs[:,60]-obs[:,61]
    op = np.where(w[tr_:] > w[tr_]+0.002)[0]
    to = tr_+op[0] if len(op) else None
    mo = obs[to,7:10] if to is not None else None
    return t0, tr_, np.round(mp,3), to, (np.round(mo,3) if mo is not None else None), d['success'][e]
rows=[]
for e,s in enumerate(seeds_tg):
    rows.append(('tg',s)+tuple([release_info(tg,e)]))
    rows.append(('tr',s)+tuple([release_info(tr,s)]))
for r in rows: print(r)
```