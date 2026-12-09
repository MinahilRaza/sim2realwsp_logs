HYPOTHESIS: Two causes: (1) the robot's 0.2 s look-ahead sent at 10 Hz turns the policy's fast velocity-feedback dither into real arm motion and a limit cycle around the goal; (2) the policy leaves a standing fingertip offset of 0.03-0.07 m because it commands the body to close the last part of the reach and the body is frozen.

The last run killed the kernel before printing anything, most likely because I indexed the compressed archives repeatedly inside loops, which reloads the full observation array each time. Nothing was learned from it and all variables are gone. I will reload the data once into plain arrays, redefine the helpers (forward kinematics, input groups, action mapping), and write the findings so far to `/work/notes.md` so they survive another restart. The body-history counterfactual and the base observation comparison will be rerun in the next step once the setup is back.

```python
import os, glob, gc, numpy as np, pandas as pd
np.set_printoptions(precision=3, suppress=True, linewidth=250)
pd.set_option('display.width', 250)

def load_npz(path, keys):
    with np.load(path, allow_pickle=True) as z:
        return {k: (z[k].astype(np.float32) if z[k].dtype == np.float64 and z[k].ndim == 3 else z[k]) for k in keys}
T = load_npz('/data/target_rollouts.npz', ['obs','actions','t','length','success','goal','goal_id','chain'])
R = load_npz('/data/train_rollouts.npz', ['obs','actions','length','success','goal','goal_id','filtered_goal','reference_goal','reference_q','reference_qd','pd_target','arm_q','arm_qd','hold_held','end_reason'])
LT = T['length'].astype(int); LR = R['length'].astype(int)
W = {nm: load_original(nm) for nm in NAMES}
def act_of(Wd, obs): return np.asarray(policy_act(Wd, np.asarray(obs, dtype=np.float32)))

b5 = 12 + 5*23
jn = ['sh0','sh1','el0','el1','wr0','wr1']
LO = np.array([-2.618,-3.142,0.0,-2.793,-1.833,-2.880]); HI = np.array([3.142,0.524,3.142,2.793,1.833,2.880])
CENTER = 0.5*(LO+HI); HALF = 0.5*(HI-LO)
DEFQ = np.array([0.0, -3.14, 3.06, 0.0, 0.0, 0.0, 0.0])
ORIG = np.array([(0.292,0,0.188),(0,0,0),(0.3385,0,0),(0.4033,0,0.075),(0,0,0),(0,0,0),(0.11745,0,0.01482)])
AXES = (2,1,1,0,1,0,1); TIP = np.array([0.104684, 0.0, -0.053345])
def rot(a, ax):
    c, s_ = np.cos(a), np.sin(a); z = np.zeros_like(a); o = np.ones_like(a)
    if ax == 0: e = (o,z,z, z,c,-s_, z,s_,c)
    elif ax == 1: e = (c,z,s_, z,o,z, -s_,z,c)
    else: e = (c,-s_,z, s_,c,z, z,z,o)
    return np.stack(e, -1).reshape(*a.shape, 3, 3)
def fk(q7):
    q7 = np.asarray(q7, float)
    Rm = np.broadcast_to(np.eye(3), (*q7.shape[:-1], 3, 3)).copy(); p = np.zeros((*q7.shape[:-1], 3))
    jp, ja = [], []
    for i, ax in enumerate(AXES):
        p = p + (Rm @ ORIG[i][:, None])[..., 0]
        jp.append(p); ja.append(Rm[..., :, ax])
        Rm = Rm @ rot(q7[..., i], ax)
    p = p + (Rm @ TIP[:, None])[..., 0]
    jp = np.stack(jp, -2); ja = np.stack(ja, -2)
    return p, np.swapaxes(np.cross(ja, p[..., None, :] - jp), -1, -2)
def group_idx():
    g = {'q':[], 'qd':[], 'target':[], 'err5':[], 'tipv':[], 'acth':list(range(150,240)), 'base':list(range(0,12))}
    for h in range(6):
        b = 12 + 23*h
        g['q'] += list(range(b, b+7)); g['qd'] += list(range(b+7, b+14)); g['target'] += list(range(b+14, b+17))
        g['err5'] += list(range(b+17, b+20)); g['tipv'] += list(range(b+20, b+23))
    return {k: np.array(v) for k, v in g.items()}
G = group_idx()

notes = """# NOTES (WSP spot arm pose reach, weight-edit repair)
## Findings so far (runs 1-14)
- Robot code: policy 50 Hz, arm command SENT every 5 steps (10 Hz, ~108 ms apart), as 1-point trajectory of duration 0.2 s,
  target = reference generator PREDICTED 0.2 s ahead (goal assumed constant). Loop mean period 21.9 ms (send step ~30 ms).
- Step test: duration 0.2 s -> 5% at 0.058 s, 50% at 0.128 s, 90% at 0.194 s; no overshoot. Dead time ~0.04 s.
- Hold gate never latched in target; latches in only 19% of training rollouts.
- Target goals 1-3: reach 0.012-0.04 m, then oscillate: tip speed mean 0.2-0.4, max 0.3-1.0 m/s; period 0.20-0.24 s = 2 send intervals
  (10 policy steps). Action std target vs train: a5 0.10-0.17 vs 0.02; a2,a3,a4 0.04-0.07 vs 0.008. qd std wr1 1.0 vs 0.13 rad/s.
- Mechanism seen in wr1 trace (target r1 steps 150-214): a5 swings +-0.3 (=+-0.86 rad), ref_q only +-0.02 rad (8 rad/s^2 limit),
  but SENT (0.2 s look-ahead) alternates 2.11 <-> 2.44 rad per send -> arm +-0.07 rad, +-2 rad/s, dead time ~2 steps.
- Attribution (freeze input groups at tail mean): oscillation is carried by VELOCITY inputs: only_qd keeps a5 std 0.10 of 0.145,
  only_tipv keeps a2 0.067; q, err5, target each < 0.006; action history alone 0.04 on a5. Same ranking in train at 1/5 amplitude.
- Standing offset (true FK distance, training): median 0.034, p95 0.053, 6/100 > 0.05. Goals 1,2,3: 0.039, 0.044, 0.049; goal 0: 0.075
  (fails in train too). Offset direction follows unused body command (low goals: tip 3-5 cm ABOVE goal, a_pitch +1.4..1.7, a_height -1..-2.3).
## To do
- body-action-history counterfactual (set body entries to nominal 0,0,+1): does commanded tip move toward goal?
- static fixed point analysis of standing offset; linearized loop analysis of oscillation; candidate edits.
## Memory warning
- kernel died in run 15: do NOT index np.load archives inside loops; load once (float32).
"""
os.makedirs('/work', exist_ok=True)
open('/work/notes.md', 'w').write(notes)
print('loaded', T['obs'].shape, R['obs'].shape, T['obs'].dtype, 'edited:', edited())
```