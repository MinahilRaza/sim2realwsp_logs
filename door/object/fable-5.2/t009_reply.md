HYPOTHESIS: The target door's lever handle has a different collision shape or placement from the training one (the hand passes through space where the training lever is), so the policy's learned hand placement no longer captures the lever and the gripper slips off during the turn.

Run 8 timed out (my per-step Python loops with thousands of sample points were too slow) and the kernel was restarted, so all variables are lost. I will redefine the helpers, write the findings so far to /work/notes.md, and repeat the swept-volume test in a much cheaper form: fewer sample points, and only the steps where the hand is within 15 cm of the handle. The test and its interpretation are unchanged: nominal lever volume that the target hand sweeps through before the handle first moves cannot exist in target, and the training data should show almost no such penetration if the hand model is right.

```python
import numpy as np, pandas as pd, time
np.set_printoptions(precision=3, suppress=True, linewidth=200)
tr = np.load('/data/train_rollouts.npz', allow_pickle=True); tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
TR = {k: tr[k] for k in ['obs', 'actions', 'rewards', 'success', 'episode_return', 'is_success']}
TG = {k: tg[k] for k in ['obs', 'actions', 'rewards', 'success', 'episode_return', 'is_success']}
PHI0 = np.arctan2(-0.10, -0.05)

open('/work/notes.md', 'w').write('''# Notes (door policy repair)
## Findings so far (runs 1-7)
- train success 94/100, target 2/20 (eps 1 and 19 succeed). Target failures: handle only reaches ~0.75-1.08 rad then springs back; hinge stays <0.04.
- Matched episodes are bit-identical until first hand/handle contact (t0 = 17..61) -> arm dynamics, controller and sensors unchanged.
- Door/handle kinematics identical (site-door offset 0.1118, handle site circle radius 0.125, hinge arc) in both envs.
- In ALL 20 matched episodes training has a hand-handle contact at t0 and target has none at the same pose (handle shows only free drift).
- During turning: train eef in handle frame y ~ -0.011 (door normal), fingers asymmetric (lever between fingers, finger hooks behind lever); target eef y ~ -0.02..-0.05, fingers symmetric and closing (nothing between fingers), eef z ~0.006-0.03 lower.
- Frame: latch frame x = lever direction (site at +0.125 from axis), y = door normal (handle sticks out along -y, toward robot), z up. PHI0 = atan2(-0.10,-0.05); hinge sign +1.
- eef_quat (obs 52:56, xyzw) frame: z = approach (points down), y = finger slide axis (~door normal).
- Run 8 timed out (python loops too slow).
''')

def quat_to_R_batch(q):  # xyzw, [N,4] -> [N,3,3]
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.stack([1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                  2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                  2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)], axis=-1)
    return R.reshape(-1, 3, 3)

def handle_frames(D, i):
    o = D['obs'][i]
    v = o[0, 3:6] - o[0, 0:3]; psi = np.arctan2(v[1], v[0]) - PHI0 + o[:, 6]
    c, s = np.cos(psi), np.sin(psi); z0 = np.zeros_like(c); o1 = np.ones_like(c)
    Rz = np.stack([c, -s, z0, s, c, z0, z0, z0, o1], -1).reshape(-1, 3, 3)
    q = o[:, 13]; cq, sq = np.cos(q), np.sin(q)
    Ry = np.stack([cq, z0, sq, z0, o1, z0, -sq, z0, cq], -1).reshape(-1, 3, 3)
    return Rz @ Ry                                   # handle frame -> world, per step

def eef_local(D, i):
    o = D['obs'][i]; Rw = handle_frames(D, i)
    return np.einsum('tji,tj->ti', Rw, o[:, 49:52] - o[:, 3:6])

rng = np.random.default_rng(0)
NP_ = 500
PALM = np.c_[rng.uniform(-0.0316, 0.0316, NP_), rng.uniform(-0.102, 0.102, NP_), rng.uniform(0.035, 0.066, NP_)]
NF = 150
FU = np.c_[rng.uniform(-0.0105, 0.0105, NF), rng.uniform(0.0, 0.014, NF), rng.uniform(0.066, 0.112, NF)]

def hand_pts_handle_frame(D, i, ts):
    o = D['obs'][i, ts]; Rw = handle_frames(D, i)[ts]; Re = quat_to_R_batch(o[:, 52:56])
    origin = o[:, 49:52] - 0.097 * Re[:, :, 2]
    A = np.einsum('tji,tjk->tik', Rw, Re)            # hand axes in handle frame
    off = np.einsum('tji,tj->ti', Rw, origin - o[:, 3:6])
    out = {}
    out['palm'] = off[:, None, :] + np.einsum('tik,nk->tni', A, PALM)
    f1 = FU[None].repeat(len(ts), 0).copy(); f1[:, :, 1] = o[:, 60][:, None] + FU[None, :, 1]
    f2 = FU[None].repeat(len(ts), 0).copy(); f2[:, :, 1] = o[:, 61][:, None] - FU[None, :, 1]
    out['f1'] = off[:, None, :] + np.einsum('tik,tnk->tni', A, f1)
    out['f2'] = off[:, None, :] + np.einsum('tik,tnk->tni', A, f2)
    return out

def in_lever(P, shrink=0.003):
    return (P[..., 0] > -0.125 + shrink) & (P[..., 0] < 0.025 - shrink) & (np.abs(P[..., 1]) < 0.015 - shrink) & (np.abs(P[..., 2]) < 0.02 - shrink)

def first_contact(D, i):
    q = D['obs'][i, :, 13]; dq = np.abs(np.diff(q))
    return int(np.argmax(dq > 5e-4)) + 1

t_start = time.time()
RES = {}
for nm, D, n in (('train', TR, 100), ('target', TG, 20)):
    pen = {'palm': [], 'f1': [], 'f2': []}; tcs = []
    for i in range(n):
        tc = first_contact(D, i); tcs.append(tc)
        ts = np.arange(0, max(tc - 1, 1))
        H = hand_pts_handle_frame(D, i, ts)
        for k in H:
            m = in_lever(H[k])
            if m.any():
                tt, nn = np.where(m)
                pen[k].append(np.c_[H[k][tt, nn], np.full(len(tt), i), ts[tt]])
    RES[nm] = (pen, tcs)
    print(nm, 'first-contact steps: mean %.1f min %d max %d' % (np.mean(tcs), np.min(tcs), np.max(tcs)))
    for k in pen:
        if pen[k]:
            P = np.concatenate(pen[k])
            print(f'   {k}: {len(P)} sampled points inside nominal lever before contact; episodes {np.unique(P[:,3]).astype(int).tolist()[:30]}')
            print('      x [%.3f, %.3f] y [%.3f, %.3f] z [%.3f, %.3f]' % (P[:,0].min(), P[:,0].max(), P[:,1].min(), P[:,1].max(), P[:,2].min(), P[:,2].max()))
        else:
            print(f'   {k}: no penetration')
print('elapsed', time.time() - t_start)
```