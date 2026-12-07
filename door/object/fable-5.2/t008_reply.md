HYPOTHESIS: The target door's lever handle has a different collision shape or placement from the training one (the hand passes through space where the training lever is), so the policy's learned hand placement no longer captures the lever and the gripper slips off during the turn.

Run 7 shows a consistent pattern in all 20 matched episodes: at the divergence step the training handle starts moving from a hand contact, while the target handle shows only its free drift (-0.00005 rad per step), so contact always happens later in target. During the turn the target fingers stay symmetric and gradually close (nothing between them), whereas in training one finger is blocked by the lever and ends hooked behind it. The grip site also drifts outward to 4-5 cm from the lever in target. To pin down the geometry I will sweep a simple model of the Panda hand (palm box plus two fingers, sizes from memory of the robosuite gripper XML, to be validated on the training data) through the recorded poses before first contact, in the handle frame. Any part of the nominal lever volume that the target hand passes through without moving the handle cannot be there in target; the same test on training data should give essentially no penetration if my hand model is right. That will show whether the target lever is thinner, shorter or displaced.

```python
# hand model in right_hand (eef_quat) frame; origin = grip_site - 0.097*z.  Sizes are REMEMBERED (robosuite panda_gripper.xml / hand.stl), validated below on training data.
def hand_points():
    rng = np.random.default_rng(0)
    pts = []; lab = []
    # palm slab (lower wide part of hand): x +-0.0316, y +-0.102, z in [0.035, 0.066]
    n = 4000
    p = np.c_[rng.uniform(-0.0316, 0.0316, n), rng.uniform(-0.102, 0.102, n), rng.uniform(0.035, 0.066, n)]
    pts.append(p); lab += ['palm'] * n
    return np.concatenate(pts), np.array(lab)
def finger_points(f1, f2, n=600):
    rng = np.random.default_rng(1)
    # finger: x +-0.0105, thickness in y ~0.012 outward from inner face, z from 0.066 to 0.112
    a = np.c_[rng.uniform(-0.0105, 0.0105, n), f1 + rng.uniform(0.0, 0.014, n), rng.uniform(0.066, 0.112, n)]
    b = np.c_[rng.uniform(-0.0105, 0.0105, n), f2 - rng.uniform(0.0, 0.014, n), rng.uniform(0.066, 0.112, n)]
    return a, b
PALM, _ = hand_points()

def handle_frame(d, i, t):
    o = d['obs'][i, t]
    v = d['obs'][i, 0, 3:6] - d['obs'][i, 0, 0:3]; psi = np.arctan2(v[1], v[0]) - PHI0 + o[6]
    c, s = np.cos(psi), np.sin(psi); Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    q = o[13]; cq, sq = np.cos(q), np.sin(q); Ry = np.array([[cq, 0, sq], [0, 1, 0], [-sq, 0, cq]])
    return Rz @ Ry

def hand_in_handle_frame(d, i, t):
    o = d['obs'][i, t]
    Rw = handle_frame(d, i, t); Re = quat_to_R(o[52:56])
    origin = o[49:52] - 0.097 * Re[:, 2]
    fa, fb = finger_points(o[60], o[61])
    out = {}
    for nm, P in (('palm', PALM), ('f1', fa), ('f2', fb)):
        W = origin + P @ Re.T
        out[nm] = (W - o[3:6]) @ Rw          # coordinates in handle frame, origin at handle site
    return out

def in_lever(P, shrink=0.0):
    # nominal lever box in handle frame (site at x=0.125 along the 0.15 lever): x in [-0.125,0.025], y +-0.015, z +-0.02
    return (P[:, 0] > -0.125 + shrink) & (P[:, 0] < 0.025 - shrink) & (np.abs(P[:, 1]) < 0.015 - shrink) & (np.abs(P[:, 2]) < 0.02 - shrink)

def first_contact(d, i):
    q = d['obs'][i, :, 13]; dq = np.abs(np.diff(q))
    return int(np.argmax(dq > 5e-4)) + 1          # first step at which handle has moved abnormally (free drift is 5e-5/step)

for nm, d, n in (('train', tr, 100), ('target', tg, 20)):
    pen_all = {'palm': [], 'f1': [], 'f2': []}
    tcs = []
    for i in range(n):
        tc = first_contact(d, i); tcs.append(tc)
        for t in range(0, tc - 1):
            H = hand_in_handle_frame(d, i, t)
            for k in H:
                m = in_lever(H[k], shrink=0.003)
                if m.any(): pen_all[k].append(np.c_[H[k][m], np.full(m.sum(), i), np.full(m.sum(), t)])
    print(nm, 'first-contact steps: mean %.1f min %d max %d' % (np.mean(tcs), np.min(tcs), np.max(tcs)))
    for k in pen_all:
        if pen_all[k]:
            P = np.concatenate(pen_all[k])
            print(f'   {k}: {len(P)} sampled points inside nominal lever before contact, episodes {np.unique(P[:,3]).astype(int).tolist()[:25]}')
            print('      x range [%.3f, %.3f] y range [%.3f, %.3f] z range [%.3f, %.3f]' % (P[:,0].min(), P[:,0].max(), P[:,1].min(), P[:,1].max(), P[:,2].min(), P[:,2].max()))
        else:
            print(f'   {k}: no penetration')
```