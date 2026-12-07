HYPOTHESIS: The target environment has a 2-step action delay (arm and gripper) and a softer arm controller (kp about 19-20 instead of 50), which make the arm slower and the policy's velocity-based gripper gate too weak, so it closes early; the delayed loop also drives a slow limit cycle.

My last reply was malformed and didn't run any code, so I'm resending the check. Run 39 confirmed what is saved. The velocity and acceleration input columns of W0 are scaled by 1.4, with b0 corrected. The seven arm rows of W2 and b2 are scaled by 0.5. The gripper row, W1 and b1 are untouched. Now I'll compare the original and edited policies on all recorded observations. I'll look at a7 sign flips by phase (pre-grasp, grasp, placed), the arm action magnitude, and the distance at which the gripper first closes. The edit should leave a7 almost unchanged during grasp and after placing, and should reduce premature closing in the target data. If it changes a7 a lot in the grasp or placed phases, or collapses the arm drive, that would refute it.

```python
import numpy as np
tr = np.load('/data/train_rollouts.npz'); tg = np.load('/data/target_rollouts.npz')
W_o = {n: load_original(n) for n in NAMES}
W_e = {n: load(n) for n in NAMES}

def acts(W, obs):
    sh = obs.shape[:-1]
    a = policy_act(W, obs.reshape(-1, 64))
    return np.asarray(a).reshape(*sh, 8)

res = {}
for nm, D in [('target', tg), ('train', tr)]:
    obs = D['obs']; ph = D['phases']
    ao = acts(W_o, obs); ae = acts(W_e, obs)
    res[nm] = (ao, ae)
    flip = (np.sign(ao[..., 7]) != np.sign(ae[..., 7]))
    print(f"== {nm}: a7 sign flip frac overall {flip.mean():.3f}; mean|a7 diff| {np.abs(ao[..., 7]-ae[..., 7]).mean():.3f}")
    grasp = ph[..., 1]; place = ph[..., 4]
    pre = ~grasp & ~place
    for lab, m in [('pre-grasp', pre), ('grasp', grasp), ('placed', place)]:
        if m.sum():
            print(f"   {lab:10s} n={m.sum():6d} flip {flip[m].mean():.3f} |da7| {np.abs(ao[..., 7]-ae[..., 7])[m].mean():.3f}"
                  f"  arm |a| orig {np.abs(ao[..., :7])[m].mean():.3f} edit {np.abs(ae[..., :7])[m].mean():.3f}")
    d = np.linalg.norm(obs[..., 0:3], axis=-1)
    for tag, a in [('orig', ao), ('edit', ae)]:
        firsts = []
        for e in range(obs.shape[0]):
            idx = np.where(a[e, :, 7] > 0)[0]
            idx = idx[idx > 2]
            if len(idx):
                firsts.append((idx[0], d[e, idx[0]]))
        if firsts:
            f = np.array(firsts)
            print(f"   {tag}: first a7>0 step median {np.median(f[:, 0]):.0f}, |m2e| median {np.median(f[:, 1]):.3f}, frac d>0.17: {(f[:, 1] > 0.17).mean():.2f}")
```