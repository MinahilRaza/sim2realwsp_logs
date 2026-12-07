HYPOTHESIS: The target environment has a slower, softer arm (about 0.71x joint speed, fitted kp about 22 vs 48) plus a 2-step action dead time; the policy reads the lower joint velocities as "approach finished", so it commands the gripper closed mid-approach, the fingers flap, and the carton is knocked over or badly grasped.

Run 40 confirmed that the saturated joint-speed ratio is 0.70-0.72 on all seven joints (mean 0.709), which is the physical basis for the 1/0.71 rescale of the joint-velocity input columns. The saved edit is still exactly that rescale of W0 columns 35-41 with the matching b0 mean correction. Before finalising I will run one self-contained check after the restart. It recomputes the edit from the original weights and compares it bit-for-bit with `/work/edited`, then recomputes the headline numbers: gripper close-command share before the grasp (original vs edited on target states, original on training states) and the action change on training states. The hypothesis is confirmed if the edited network's pre-grasp close share on target states falls to about the training level while the holding-phase commands stay unchanged. It would be refuted if the close share stays near the original target value.

```python
import numpy as np, os
np.random.seed(0)
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
Worig = {n: load_original(n) for n in ['W0','b0','W1','b1','W2','b2']}
Wcur = current_weights()
# 1) recompute the edit from the originals and compare with what is saved
s = 0.71
mean = np.asarray(NORM['obs_mean']).ravel(); var = np.asarray(NORM['obs_var']).ravel(); eps = float(np.asarray(NORM['epsilon']))
std = np.sqrt(var + eps)
sl = slice(35, 42)
W0n = Worig['W0'].copy(); b0n = Worig['b0'].copy()
W0n[:, sl] = Worig['W0'][:, sl] / s
b0n = b0n + Worig['W0'][:, sl] @ (mean[sl] / std[sl] * (1.0 / s - 1.0))
print('edited tensors:', edited())
print('max |W0 saved - recomputed| =', float(np.abs(Wcur['W0'] - W0n).max()), ' max |b0 saved - recomputed| =', float(np.abs(Wcur['b0'] - b0n).max()))
other = [k for k in ['W1','b1','W2','b2'] if not np.array_equal(Wcur[k], Worig[k])]
print('other tensors changed:', other)
cols_changed = np.where(np.abs(Wcur['W0'] - Worig['W0']).max(0) > 0)[0]
print('W0 columns changed:', cols_changed.tolist())
b1 = '/work/best_1'
if os.path.isdir(b1):
    for f in sorted(os.listdir(b1)):
        a = np.load(os.path.join(b1, f)); b = np.load(os.path.join('/work/edited', f)) if os.path.exists(os.path.join('/work/edited', f)) else None
        print('best_1', f, 'equal to edited:', b is not None and np.array_equal(a, b))

def act(W, obs):
    out = policy_forward(W, obs)[-1]
    return np.asarray(out)

# 2) headline numbers
def pre_grasp_mask(d, lo=5):
    E, T = d['obs'].shape[:2]
    g = d['phase_first_step'][:, 1].astype(int)
    m = np.zeros((E, T), bool)
    for e in range(E):
        end = g[e] if g[e] >= 0 else T
        m[e, lo:end] = True
    return m
def hold_mask(d):
    return d['phases'][:, :, 1] & d['phases'][:, :, 2]   # grasp and lift
print('success: target %d/20, training(first 20) %d/20, training all %d/100' % (tg['success'].sum(), tr['success'][:20].sum(), tr['success'].sum()))
for name, d in [('target', tg), ('training', tr)]:
    obs = d['obs'].reshape(-1, 64)
    ao = act(Worig, obs).reshape(d['obs'].shape[0], 500, 8)
    ae = act(Wcur, obs).reshape(d['obs'].shape[0], 500, 8)
    m = pre_grasp_mask(d); h = hold_mask(d)
    print(name, 'pre-grasp steps', int(m.sum()),
          '| close share (a7>0) original %.3f edited %.3f' % ((ao[m][:, 7] > 0).mean(), (ae[m][:, 7] > 0).mean()),
          '| median a7 original %.2f edited %.2f' % (np.median(ao[m][:, 7]), np.median(ae[m][:, 7])))
    print('   holding (grasp&lift) steps', int(h.sum()), 'close share original %.3f edited %.3f' % ((ao[h][:, 7] > 0).mean(), (ae[h][:, 7] > 0).mean()))
    dc = np.abs(np.clip(ae, -1, 1) - np.clip(ao, -1, 1))
    print('   mean |clipped action change| arm %.3f gripper %.3f' % (dc[..., :7].mean(), dc[..., 7].mean()))
# 3) emulate the edited net reading target velocities as the original reads training-speed velocities
obs_t = tg['obs'].reshape(-1, 64).copy(); obs_t2 = obs_t.copy(); obs_t2[:, sl] = obs_t2[:, sl] / s
a_emul = act(Worig, obs_t2); a_edit = act(Wcur, obs_t)
print('edited(obs) vs original(obs with vel/0.71): max abs diff %.2e (differences only where the normalised velocity is clipped)' % np.abs(a_emul - a_edit).max())
# 4) sensitivity of the close share to the scale factor
m = pre_grasp_mask(tg)
for sc in [0.60, 0.65, 0.71, 0.78, 0.85, 1.0]:
    o2 = tg['obs'].reshape(-1, 64).copy(); o2[:, sl] = o2[:, sl] / sc
    a = act(Worig, o2).reshape(20, 500, 8)
    print('scale %.2f: target pre-grasp close share %.3f' % (sc, (a[m][:, 7] > 0).mean()))
```