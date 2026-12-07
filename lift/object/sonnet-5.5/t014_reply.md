HYPOTHESIS: the larger target cube leaves the closed-finger width at 0.050 m (aligned) to about 0.070 m (corner grasp). The policy reads this as an incompletely closed gripper, so the lift is slow and delayed and the grasp is less secure.

The last block only printed the structure of the normalisation constants. Now I'll use them. For the finger inputs (obs 56-59) I'll print the normalisation scale, the size of the first-layer weights on them, and how much the output changes when the finger reading is rescaled by 1/1.17, in the approach state (width 0.08) and in the held state. If the action barely reacts at width 0.08, a simple column rescaling is safe there.

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
mu = np.asarray(NORM['obs_mean']); var = np.asarray(NORM['obs_var']); eps = NORM['epsilon']; clipv = NORM['clip_obs']
sd = np.sqrt(var+eps)
print('clip', clipv, 'eps', eps)
for j in [2,9,56,57,58,59]:
    print(j, 'mean %.4f sd %.4f' % (mu[j], sd[j]), ' |W0 col| mean %.3f max %.3f' % (np.abs(W['W0'][:,j]).mean(), np.abs(W['W0'][:,j]).max()))
print('typical |W0 col| mean over all inputs', np.abs(W['W0']).mean(0).round(2))
# hold-phase / approach-phase / grasp-phase obs from training for sensitivity
def phase_obs(o, s, lo, hi):
    return o[:, lo:hi].reshape(-1,60)
Oapp = phase_obs(o_tr, s_tr, 0, 70)       # approach: width 0.08
Ohold = o_tr[hold_mask(s_tr)]
r = 1.17
def scaled(O, r, pivot=0.0):
    O2 = O.copy()
    O2[:,56] = pivot + (O[:,56]-pivot)/r; O2[:,57] = -pivot + (O[:,57]+pivot)/r
    return O2
for nm,O in [('approach(t<70)',Oapp),('hold',Ohold)]:
    b = policy_act(W, O)
    d = policy_act(W, scaled(O, r)) - b
    print(nm, 'finger q/1.17 about 0: mean|d a| per dim', np.abs(d).mean(0), ' frac clipped changes>0.2:', (np.abs(d)>0.2).mean(0))
    d2 = policy_act(W, scaled(O, 1/1.2, pivot=0.04)) - b   # k=1.2 about open
    print(nm, 'k=1.2 about open (0.04): mean|d a|', np.abs(d2).mean(0))
```