HYPOTHESIS: In the target environment robot0's joint-impedance damping is about halved (damping ratio ~0.5 instead of 1). Robot0 therefore overshoots and moves up to about 1.6x faster, pushes or rotates the pot before both grippers close, and oscillates while holding it.

Run 40 showed that edit A gives the intended small changes on j1 and j2. On joint 6, though, it shifts robot0's commands by up to about -0.9, even in the training episode 5, where robot0's j6 velocity is small. The intended -K*v term should only be about -0.04 there, so this shift is probably an unintended bias. A likely source is the original contributions of the repurposed units that were removed ("freeze cost"). Before going further I will measure, per joint and per environment, how far A departs from its intended form clip(s*pre - K*v). I will also split that departure into the part predicted by the velocity term and the rest. If the j6 residual is large and systematic, the unit choice or the bias handling in A needs repair. If it is small on average, the run-40 traces were just unusual episodes.

```python
import numpy as np, os
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print('build_A' in globals(), sorted([k for k in globals().keys() if not k.startswith('_')])[:80])
Wo = {n: load_original(n) for n in NAMES}
Wc = current_weights()
def pre_out(W, obs):
    o = obs.reshape(-1, 119)
    r = policy_forward(W, o)
    return np.asarray(r[5]).reshape(obs.shape[:-1]+(16,))
s, K = 0.862, 2.0
vsl = OBS_FIELDS['robot0_joint_vel']
for name, D in [('train', tr), ('target', tg)]:
    obs = D['obs']
    po = pre_out(Wo, obs); pc = pre_out(Wc, obs)
    v = obs[..., vsl]
    ideal = s*po[..., :7] - K*v
    res = pc[..., :7] - ideal          # pre-clip residual
    resc = np.clip(pc[..., :7], -1, 1) - np.clip(ideal, -1, 1)
    print(name, 'mean |pre residual| per joint', np.round(np.abs(res).mean((0, 1)), 3))
    print(name, 'mean pre residual (bias)    ', np.round(res.mean((0, 1)), 3))
    print(name, 'mean |clipped residual|     ', np.round(np.abs(resc).mean((0, 1)), 3))
    print(name, 'mean |K v| per joint         ', np.round(np.abs(K*v).mean((0, 1)), 3))
    print(name, 'r1+grip mean|d clipped|', np.round(np.abs(np.clip(pc, -1, 1)-np.clip(po, -1, 1))[..., 7:].mean((0, 1)), 3))
```