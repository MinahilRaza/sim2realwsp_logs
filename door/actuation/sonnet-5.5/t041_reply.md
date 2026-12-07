HYPOTHESIS: In the target the joint actions take effect 2 control steps late and the joint controller is about half as stiff (kp roughly 25 instead of 50). Joint motion per action is then smaller and late, so the arm drifts off the trained path and stalls while pushing the handle with too little force.

Run 40 showed that a stall also occurs in training on a high-rotation episode (ep 11), so stalls are not purely target-specific. Rotation is a secondary factor and the delay and gain mismatch is still the main suspect. Before designing edits I need to know how much headroom the policy has. I'll look at the pre-clip outputs in the stalled target episodes. If j2 and j3 sit far above +1, the policy already wants more than the actuator can deliver. If the other joints sit near 0.5, a gain-compensating rescale of their output rows would double their push. I'll also check that the kernel state survived.

```python
import numpy as np, pandas as pd
print([k for k in globals().keys() if not k.startswith('_')][:60])
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
W0 = {n: load_original(n) for n in NAMES}
print({n: W0[n].shape for n in NAMES})
# pre-clip outputs on target
def pre_out(W, obs):
    x, pre0, h0, pre1, h1, out = policy_forward(W, obs)
    return out
Eg = tg['obs'].shape[0]
succ_t = tg['success']; print('target success', succ_t.astype(int), succ_t.mean())
for e in range(Eg):
    if succ_t[e]: continue
    o = tg['obs'][e]
    out = np.asarray(pre_out(W0, o))
    hq = o[:,13]; hg = o[:,6]
    # find stall region: last 100 steps
    print(e, 'h_end %.2f hinge_end %.3f' % (hq[-1], hg[-1]), 'pre-clip mean last100:', np.round(out[-100:].mean(0),2))
```