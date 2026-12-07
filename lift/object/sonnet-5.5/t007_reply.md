HYPOTHESIS: the target cube is larger (half-size about 2.43 cm), so the finger-width and cube-height inputs sit outside the range the policy saw during training, and the policy's gripper and lift outputs go wrong when the cube is held.

Clean target episodes settle about 8 mm lower than training (eef z 0.858 vs 0.866), and the mean gripper command in the hold phase is clearly weaker (0.1-0.4 vs 0.5-0.8). Held finger width is 0.050-0.054 m against 0.042-0.045 m in training. My first guess is that the policy reads the finger-width and cube-z inputs and reacts to their shifted values. I'll test this directly with counterfactual forward passes: first the gripper command statistics, then shifts of the finger-width and cube-z inputs applied to the target hold-phase observations, to see which shift changes which action.

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
W = current_weights()
print({k:v.shape for k,v in W.items()}) if isinstance(W,dict) else print(type(W))
# gripper command stats in hold phase (lifted, t>=130)
def hold_mask(s, t0=130):
    m = s.copy(); m[:,:t0]=False; return m
for name,a,s in [('tr',a_tr,s_tr),('tg',a_tg,s_tg)]:
    m = hold_mask(s)
    ag = a[...,7][m]
    print(name,'hold-phase n',m.sum(),'a_grip mean %.3f frac<0 %.3f frac>0.5 %.3f'%(ag.mean(), (ag<0).mean(), (ag>0.5).mean()))
# successful hold-phase obs from target
m_tg = hold_mask(s_tg); O = o_tg[m_tg]
base = policy_act(W, O)
print('base mean action', base.mean(0))
def pert(idx, delta):
    O2 = O.copy(); O2[:, idx] += delta
    return policy_act(W, O2) - base
tests = {
 'cube z -3.5mm (cube_pos z only)': ([2], -0.0035),
 'g2c z -3.5mm only': ([9], -0.0035),
 'cube z & g2c z -3.5mm': ([2,9], -0.0035),
 'finger q1 -4mm, q2 +4mm (width -8mm)': None,
}
for k,v in tests.items():
    if v is None:
        O2 = O.copy(); O2[:,56]-=0.004; O2[:,57]+=0.004
        d = policy_act(W,O2)-base
    else:
        d = pert(*v)
    print(k, 'mean d action', d.mean(0))
```