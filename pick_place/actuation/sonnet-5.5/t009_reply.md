HYPOTHESIS: the policy reads joint velocity and acceleration as a "have I arrived / what was I just doing" cue, especially for the gripper command. In the target these signals are weaker (a softer controller) and stale (2-step delay), so it closes the gripper too early and too far from the carton.

The group ablation shows joint_vel is the strongest driver of a7 (mean |Δa7| of 0.72 in training, 0.85 in target), followed by joint_acc. In the target the first close command comes at distance 0.175 m to the carton against 0.121 m in training, with mean |joint_vel| of 0.08 against 0.104 and mean |joint_acc| of 0.13 against 0.40. That fits a premature close triggered by low speed. I will now measure the speed-signal ratios between environments, the sign of the dependence of the actions on joint_vel (damping or momentum), and how a7 reacts to rescaling joint_vel and joint_acc on target observations, using a premature-close statistic.

```python
import numpy as np
jv = sl['joint_vel']; ja = sl['joint_acc']
# 1) Speed-signal ratios: over steps 8..40 (arm moving toward carton), matched episodes
def stat(O, a, b, s): 
    x=O[:,a:b,s]; return np.abs(x).mean(), x.std()
for nm,O in [('train20',O_trall[:20]),('target',O_tg)]:
    print(nm,'|jvel| mean/std, steps 8-40:',np.round(stat(O,8,40,jv),4),' |jacc|:',np.round(stat(O,8,40,ja),4), ' steps 40-100 jvel',np.round(stat(O,40,100,jv),4),' jacc',np.round(stat(O,40,100,ja),4))
# per-joint ratio of std
print('per-joint std ratio vel target/train (steps 8-100):', np.round(O_tg[:,8:100,jv].std((0,1))/O_trall[:20,8:100,jv].std((0,1)),2))
print('per-joint std ratio acc target/train (steps 8-100):', np.round(O_tg[:,8:100,ja].std((0,1))/O_trall[:20,8:100,ja].std((0,1)),2))

# 2) Sign of dependence on joint_vel: perturb joint_vel j by +delta (raw rad/s) and look at delta a_j, delta a7
O = O_trall[:,:120].reshape(-1,64)
base = policy_act(W,O)
sd_v = np.sqrt(NORM['obs_var'][jv]+NORM['epsilon']) if isinstance(NORM,dict) else None
print('vel std (norm):', None if sd_v is None else np.round(sd_v,3))
dv=0.1
for j in range(7):
    O2=O.copy(); O2[:,35+j]+=dv
    d=policy_act(W,O2)-base
    print(f'joint {j}: d a_j = {d[:,j].mean():+.3f}  mean|d a_j|={np.abs(d[:,j]).mean():.3f}  d a7={d[:,7].mean():+.3f}  mean|d a7|={np.abs(d[:,7]).mean():.3f}')
print({k:(np.shape(v)) for k,v in NORM.items()} if isinstance(NORM,dict) else type(NORM))
```