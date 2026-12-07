HYPOTHESIS: The target cube is about 3x heavier, so the arm sags under load in holds, and the cube is not pushed to the finger centre during grasping, leaving an off-centre clamp whose sideways-error reading (g2c_y, finger asymmetry) and tilt reading drive the hand down or freeze it.

The integrity check passed: `/work/edited` equals `/work/best_2`, only W0 columns 3, 4, 56, 57, b0, three W2 entries on unit 125 and three b2 entries changed, and no tensor is a constant multiple of the original. One number needs explaining before I finish. With this run's crude "hand open and more than 3 cm from the cube" mask, the training change is 0.05 while the target change is 0.0007, whereas my earlier pre-contact check gave 0.0005. I expect the mask is also catching late training steps where the hand has re-opened over a tipped or dropped cube, where the tilt edit is meant to act. I will split that mask by time and by episode, and separately report clean episodes versus stall, jam and frozen episodes for the gripper command. If the change is confined to post-contact re-open states with a tilted cube, the edit is behaving as designed; if it shows up in the first approach (t < 70) of ordinary episodes, something is wrong.

```python
import numpy as np
orig = {n: load_original(n) for n in ['W0','b0','W1','b1','W2','b2']}
ed = current_weights()
def acts(W, obs):
    return policy_act(W, obs.reshape(-1, 60)).reshape(obs.shape[:-1] + (8,))
def tilt_deg(obs):
    qx, qy = obs[..., 3], obs[..., 4]
    return np.degrees(2*np.arcsin(np.clip(np.sqrt(qx**2 + qy**2), 0, 1)))
lines = []
for tag, f in [('train', '/data/train_rollouts.npz'), ('target', '/data/target_rollouts.npz')]:
    D = np.load(f, allow_pickle=True)
    obs = D['obs']; E = obs.shape[0]
    a0 = acts(orig, obs); a1 = acts(ed, obs); d = a1 - a0
    opening = obs[..., 56] - obs[..., 57]
    cz = obs[..., 2] - 0.80
    g2c = np.linalg.norm(obs[..., 7:10], axis=-1)
    tl = tilt_deg(obs)
    t = np.broadcast_to(np.arange(500), (E, 500))
    pre = (g2c > 0.03) & (opening > 0.07)
    early = pre & (t < 70)
    late = pre & (t >= 70)
    print(f'--- {tag}: open-hand-far mask: early (t<70) n={int(early.sum())}, mean|d arm| {np.abs(d[early][:, :7]).mean():.4f}, max {np.abs(d[early][:, :7]).max():.3f}, cube tilt max {tl[early].max():.2f} deg')
    if late.sum():
        print(f'    late (t>=70) n={int(late.sum())}, mean|d arm| {np.abs(d[late][:, :7]).mean():.4f}, tilt median {np.median(tl[late]):.1f} deg; episodes:',
              [(int(e), int(late[e].sum()), round(float(np.abs(d[e][late[e]][:, :7]).mean()), 3), round(float(np.median(tl[e][late[e]])), 1), bool(D['success'][e])) for e in range(E) if late[e].sum() > 0][:25])
        # dependence on tilt among late steps
        for lo, hi in [(0, 2), (2, 10), (10, 45), (45, 181)]:
            m = late & (tl >= lo) & (tl < hi)
            if m.sum(): print(f'      tilt {lo:3d}-{hi:3d} deg: n={int(m.sum()):5d} mean|d arm| {np.abs(d[m][:, :7]).mean():.4f}')
    # clean vs troubled episodes: closed-hand / near phases
    succ = D['success'].astype(bool)
    first_lift = np.array([np.argmax(cz[e] > 0.04) if (cz[e] > 0.04).any() else -1 for e in range(E)])
    clean = succ & (first_lift > 0) & (first_lift < 115)
    lifted = cz > 0.04
    near = (~pre) & (~lifted)
    for nm, sel in [('clean episodes', clean), ('other episodes', ~clean)]:
        for ph, m0 in [('near/grasp', near), ('lifted', lifted)]:
            m = m0 & sel[:, None]
            if m.sum() == 0: continue
            s = (f'{tag:6s} {nm:14s} (n_ep={int(sel.sum()):3d}) {ph:10s} n={int(m.sum()):6d} | mean|d arm| {np.abs(d[m][:, :7]).mean():.4f} | d a1 {d[m][:,1].mean():+.3f} d a3 {d[m][:,3].mean():+.3f} d a5 {d[m][:,5].mean():+.3f}'
                 f' | a7>0 {np.mean(a0[m][:,7]>0):.3f} -> {np.mean(a1[m][:,7]>0):.3f} | a7 mean {a0[m][:,7].mean():+.3f} -> {a1[m][:,7].mean():+.3f}')
            print(s); lines.append(s)
with open('/work/notes.md', 'a') as fh:
    fh.write('- Run 82: clean vs other episodes, phase table (edited vs original on recorded obs):\n')
    for s in lines: fh.write('  ' + s + '\n')
```