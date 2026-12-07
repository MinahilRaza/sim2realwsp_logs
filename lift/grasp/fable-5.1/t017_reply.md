HYPOTHESIS: the policy's gripper decision has a strong self-reinforcing dependence on the finger positions and its lift decision requires both fingers to read closed; in the target's stiff-contact world this produces permanent deadlocks that in training resolved by themselves because the soft cube dropped out.

The kernel died because my einsum built an enormous intermediate; I will recompute the Jacobian with sequential batched matrix products (W2·diag(1−h1²)·W1·diag(1−h0²)·W0), which is cheap. I also have to reload all data and helpers after the restart, and I will write the findings so far to /work/notes.md. The sensitivity analysis should show whether a_grip is dominated by the gripper_qpos inputs in the closed-finger states (feedback loop) and by gripper_to_cube_pos in the open-finger approach states.

```python
import numpy as np, pandas as pd, os, shutil
from scipy.spatial.transform import Rotation as Rot
np.set_printoptions(precision=4, suppress=True, linewidth=150)
tr = np.load('/data/train_rollouts.npz', allow_pickle=True); tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
otr=tr['obs']; otg=tg['obs']; A_tr=tr['actions']; A_tg=tg['actions']
Otr = otr.reshape(-1,60); Atr = A_tr.reshape(-1,8); Str = tr['is_success'].reshape(-1).astype(bool)
Otg = otg.reshape(-1,60); Atg = A_tg.reshape(-1,8); Stg = tg['is_success'].reshape(-1).astype(bool)
d_tr = np.linalg.norm(Otr[:,7:10],axis=1); sep_tr = Otr[:,56]-Otr[:,57]; ontable = Otr[:,2] < 0.825
d_tg = np.linalg.norm(Otg[:,7:10],axis=1); sep_tg = Otg[:,56]-Otg[:,57]
names60 = sum([[f'{k}{j}' for j in range(v.stop-v.start)] for k,v in OBS_FIELDS.items()],[])
def jac(Wd, obs):
    x,pre0,h0,pre1,h1,out = policy_forward(Wd, obs)
    A = (1-h1**2)[:,None,:]*Wd['W2'][None]          # [n,8,256]
    B = A @ Wd['W1']                                  # [n,8,256]
    C = B*(1-h0**2)[:,None,:]
    J = C @ Wd['W0']                                  # [n,8,60]
    return J,x,h0,h1,out
W = current_weights()
closed = sep_tr<0.06; openf = sep_tr>0.075
ph = {'approach(open,d>0.03)': ontable & openf & (d_tr>0.03), 'closing(open,d<0.02)': ontable & openf & (d_tr<0.02), 'hold(lifted)': Str, 'closed on table d>0.025': ontable & closed & (d_tr>0.025)}
rng=np.random.default_rng(0)
for k,m in ph.items():
    idx = rng.choice(np.where(m)[0], min(1500,m.sum()), replace=False)
    J,x,h0,h1,out = jac(W, Otr[idx]); Jg = J[:,7,:]; sens = np.abs(Jg).mean(0); top = np.argsort(-sens)[:10]
    print(f'{k} n={m.sum()}: top |dgrip/dx|:', [(names60[t], sens[t].round(2), Jg[:,t].mean().round(2)) for t in top])
for kk,(i,t0,t1) in {'ep16':(16,150,400),'ep18':(18,150,330),'ep15':(15,150,480),'ep6':(6,150,480)}.items():
    O = otg[i,t0:t1]; J,x,h0,h1,out = jac(W,O); Jg=J[:,7,:]; sens=np.abs(Jg).mean(0); top=np.argsort(-sens)[:8]
    print(f'target {kk} deadlock: mean a_grip {out[:,7].mean():.2f} top:', [(names60[t], Jg[:,t].mean().round(2)) for t in top])
notes = """# Notes
## Diagnosis so far
- Train success 91/100, target 85/20 (eps 6,15,16 fail; eps 0,8,18 lose cube and regrasp). Actions reproduce from weights (3e-8).
- Free-motion phase identical to 1e-6 -> arm/controller unchanged. Divergence starts exactly when fingers touch cube.
- TRAIN: fingers sink deep into cube during hold (sep 0.052->0.015 in ep0 while still lifted; cube keeps 54deg yaw, tilts 10deg) = very soft contact / impalement.
- TARGET: fingers stop at cube surface (sep constant), i.e. stiff contact (heavier/harder cube or weaker gripper). Diagonal grasps (relyaw ~45-60deg) pop out under squeeze (ep0 t=150, ep8 t=120, a_grip=+1 at the time).
- Gripper control integrates sign(a_grip) (magnitude irrelevant; chatter +-1 cancels).
- Deadlocks in target: ep16/18 one finger ~0.015, other finger fully open -0.040, cube wedged (z 0.827), no pad contact, a_grip~+0.7, arm static for 350-450 steps. ep15: fingers fully closed, cube 5cm away, a_grip +0.5, static. ep6: cube held asymmetric fingers (0.015/-0.034) at z 0.83, policy never lifts.
- Training P(a_grip>0 | fingers closed) = 0.87-0.97 for d up to 6cm (feedback loop); with open fingers P follows d properly.
"""
open('/work/notes.md','w').write(notes)
```