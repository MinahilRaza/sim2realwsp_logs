HYPOTHESIS: Two causes: (1) the robot's 0.2 s look-ahead sent at 10 Hz turns the policy's fast velocity-feedback dither into real arm motion and a limit cycle around the goal; (2) the arm pathway reads the measured body pitch and roll and holds the fingertip 0.03-0.07 m off the goal until the body reaches the pose the policy commands, which never happens with the body frozen.

The last run timed out at 300 s, because my per-sample fitting loop in plain Python was far too slow, and the kernel restart wiped all variables again. No fit result was obtained. I will restore the setup in one compact block (data loaded once, forward kinematics, reference generator, hold gate, policy forward pass), save a compact copy of the robot logs to `/work` so reloading is fast, and append the findings since the last notes update, including the two restarts and their causes. The arm response fit will follow in the next run in vectorised form (planned trajectory evaluated per command segment, tracking lag applied as a discrete filter) over a small grid, which should take seconds.

```python
import os, glob, gc, numpy as np, pandas as pd
np.set_printoptions(precision=3, suppress=True, linewidth=250); pd.set_option('display.width', 250)

def load_npz(path, keys):
    with np.load(path, allow_pickle=True) as z:
        return {k: (z[k].astype(np.float32) if z[k].dtype == np.float64 and z[k].ndim == 3 else z[k]) for k in keys}
T = load_npz('/data/target_rollouts.npz', ['obs','actions','t','length','success','goal','goal_id','chain'])
R = load_npz('/data/train_rollouts.npz', ['obs','actions','length','success','goal','goal_id','filtered_goal','reference_goal','reference_q','reference_qd','pd_target','arm_q','arm_qd','hold_held','end_reason'])
LT = T['length'].astype(int); LR = R['length'].astype(int)
W = {nm: load_original(nm) for nm in NAMES}
Wn = {k: np.asarray(v, dtype=np.float64) for k, v in W.items()}
def act_of(Wd, obs): return np.asarray(policy_act(Wd, np.asarray(obs, dtype=np.float32)))
def fwd(Wd, x):
    h = x
    for i in range(3):
        z = Wd[f'W{i}'] @ h + Wd[f'b{i}']
        h = np.where(z > 0, z, np.exp(np.minimum(z, 0)) - 1)
    return Wd['W3'] @ h + Wd['b3']
def fwd_batch(Wd, X):
    h = np.asarray(X, float)
    for i in range(3):
        z = h @ Wd[f'W{i}'].T + Wd[f'b{i}']
        h = np.where(z > 0, z, np.exp(np.minimum(z, 0)) - 1)
    return h @ Wd['W3'].T + Wd['b3']

b5 = 12 + 5*23; jn = ['sh0','sh1','el0','el1','wr0','wr1']
LO = np.array([-2.618,-3.142,0.0,-2.793,-1.833,-2.880]); HI = np.array([3.142,0.524,3.142,2.793,1.833,2.880])
CENTER = 0.5*(LO+HI); HALF = 0.5*(HI-LO); DEFQ = np.array([0.0, -3.14, 3.06, 0.0, 0.0, 0.0, 0.0])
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
    Rm = np.broadcast_to(np.eye(3), (*q7.shape[:-1], 3, 3)).copy(); p = np.zeros((*q7.shape[:-1], 3)); jp, ja = [], []
    for i, ax in enumerate(AXES):
        p = p + (Rm @ ORIG[i][:, None])[..., 0]; jp.append(p); ja.append(Rm[..., :, ax]); Rm = Rm @ rot(q7[..., i], ax)
    p = p + (Rm @ TIP[:, None])[..., 0]; jp = np.stack(jp, -2); ja = np.stack(ja, -2)
    return p, np.swapaxes(np.cross(ja, p[..., None, :] - jp), -1, -2)
def hermite(q0, v0, q1, D, tau):
    u = np.clip(tau/D, 0.0, 1.0)
    q = (2*u**3 - 3*u**2 + 1)*q0 + (u**3 - 2*u**2 + u)*D*v0 + (-2*u**3 + 3*u**2)*q1
    v = ((6*u**2 - 6*u)/D)*q0 + (3*u**2 - 4*u + 1)*v0 + ((-6*u**2 + 6*u)/D)*q1
    return q, np.where(tau >= D, 0.0, v)

# compact robot logs (saved once)
cp = '/work/logs_compact.npz'
if not os.path.exists(cp):
    files = sorted(glob.glob('/data/robot_logs/policy_debug_*.csv'))
    def colset(nm, n): return [f'{nm}[{i}]' for i in range(n)]
    spec = [('arm_q', 7), ('arm_qd', 7), ('policy_arm_des', 6), ('arm_ref_q', 6), ('arm_ref_v', 6), ('arm_ref_desired', 6), ('arm_ref_goal', 6), ('sent_arm', 6), ('current_target_b', 3)]
    use = ['t', 'loop_t', 'sent_arm_t', 'hold_held'] + sum([colset(a, b) for a, b in spec], [])
    out = {}
    for k, f in enumerate(files):
        d = pd.read_csv(f, usecols=use, low_memory=False); n = int(LT[k])
        for c in ['t', 'loop_t', 'sent_arm_t', 'hold_held']: out[f'{k}_{c}'] = pd.to_numeric(d[c], errors='coerce').values[:n].astype(float)
        for nm, m in spec: out[f'{k}_{nm}'] = d[colset(nm, m)].apply(pd.to_numeric, errors='coerce').values[:n].astype(float)
        del d
    np.savez(cp, **out); del out; gc.collect()
with np.load(cp) as z:
    LG = [{key.split('_', 1)[1]: z[key] for key in z.files if key.startswith(f'{k}_')} for k in range(20)]
print('setup ok', len(LG), LG[1]['arm_q'].shape, sorted(LG[1].keys()))

with open('/work/notes.md', 'a') as f:
    f.write("""
## Runs 17-25
- Body entries of action history -> nominal does NOT reduce the hold offset (often worse): refuted as the cause.
- Static fixed point analysis (noise-free static obs, iterate policy to q = its own target) reproduces training hold offsets
  (goal0 0.073, g1 0.038, g2 0.044, g3 0.048). So offset is a static property of the policy mapping.
- Static interventions: err5 x2 -> ~0.027, x3 -> ~0.020 (modest). Body pose+gravity inputs set to the COMMANDED pose -> 0.009-0.022
  (goal 0: 0.034). Graded: fraction 0/0.5/1/1.5 -> 0.044/0.026/0.013/0.018 (goal 2). Pitch dominates, roll matters when roll cmd large,
  height negligible. => arm anticipates body motion (commanded minus measured pitch/roll). Candidate edit: route own pitch/roll
  command (action history) into first-layer reading of body pitch/roll (obs 9,10 and gravity x,y = obs 6,7).
- Real arm response: step test fits dead time ~0.02 s + cubic (zero end velocity) over commanded duration. Replay of logged sent
  commands (new cubic from current q,qd at each command): q rms 0.004-0.009 rad; best dead: wrist 0.02, shoulder/elbow 0.03-0.04 s.
- Wrapper path reimplemented in numpy (action filter, ref gen, predict 0.2 s): matches logs to 1e-7. Cycle: send step 29.4 ms,
  other steps 20.0 ms; send 8 ms after state read.
- Offline closed loop (policy + wrapper + ideal cubic arm): oscillates, gate never latches, but FAR too violent (tip 1.3-2 m/s vs
  0.2-0.4 recorded; proximal joints 5-8x too much; wr1 matches). Arm model too responsive for heavy joints -> need tracking lag fit.
- Kernel restarts: run 15 (memory, npz indexing in loops), run 25 (timeout, per-sample python loops). Keep code vectorised; logs
  cached in /work/logs_compact.npz.
""")
```