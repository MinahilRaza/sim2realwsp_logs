HYPOTHESIS: The target cube is about 3x heavier, so the arm sags under load in holds, and the cube is not pushed to the finger centre during grasping, leaving an off-centre clamp whose sideways-error reading (g2c_y, finger asymmetry) and tilt reading drive the hand down or freeze it.

Run 80 showed the saved edit changes the grasp-formation window only where it should. In the three off-centre clamps (ep6, ep16, ep18) the vertical drive flips from pushing down (-0.11, -0.22, -0.16) to lifting (+0.06 to +0.07). In clean grasps the arm actions move by 0.01-0.07 with at most 3 gripper sign flips per 27 steps. Training episodes are barely touched (median arm change 0.030).

I now want one last integrity check before finishing. It confirms that `/work/edited` is identical to `/work/best_2`, that only W0, b0, W2 and b2 differ from the original, and that no tensor is a pure constant multiple of the original. It also recomputes the action changes by phase on all recorded data and appends the result to the notes. If the files match and the pre-contact change is still about 0.0005, I will finalise; a mismatch would mean the saved edit is not the one I analysed.

```python
import numpy as np, os
names = ['W0','b0','W1','b1','W2','b2']
orig = {n: load_original(n) for n in names}
ed = {}
for n in names:
    p = f'/work/edited/{n}.npy'
    ed[n] = np.load(p) if os.path.exists(p) else orig[n].copy()
b2d = {}
for n in names:
    p = f'/work/best_2/{n}.npy'
    b2d[n] = np.load(p) if os.path.exists(p) else orig[n].copy()
print('files in edited:', sorted(os.listdir('/work/edited')), '| best_2:', sorted(os.listdir('/work/best_2')))
for n in names:
    d = ed[n] - orig[n]
    same_b2 = np.array_equal(ed[n], b2d[n])
    # check for pure scalar multiple
    ratio = None
    if np.abs(d).max() > 0:
        m = np.abs(orig[n]) > 1e-8
        r = ed[n][m] / orig[n][m]
        ratio = (r.min(), r.max())
    print(f'{n}: shape {ed[n].shape} == {orig[n].shape} | max|d| {np.abs(d).max():.4g} | n changed {int((np.abs(d)>0).sum())} / {d.size} | equals best_2: {same_b2} | ratio range {ratio}')

# which W0 columns changed
dW0 = ed['W0'] - orig['W0']
print('W0 columns changed:', np.where(np.abs(dW0).max(0) > 0)[0])
dW2 = ed['W2'] - orig['W2']
print('W2 entries changed (row, col, delta):', [(int(i), int(j), float(np.round(dW2[i, j], 4))) for i, j in zip(*np.where(np.abs(dW2) > 0))])
print('b2 delta:', np.round(ed['b2'] - orig['b2'], 4))

# action change by phase on all recorded data
def acts(W, obs):
    return policy_act(W, obs.reshape(-1, 60)).reshape(obs.shape[:-1] + (8,))
out = []
for tag, f in [('train', '/data/train_rollouts.npz'), ('target', '/data/target_rollouts.npz')]:
    D = np.load(f, allow_pickle=True)
    obs = D['obs']
    a0 = acts(orig, obs); a1 = acts(ed, obs)
    d = a1 - a0
    opening = obs[..., 56] - obs[..., 57]
    cz = obs[..., 2] - 0.80
    g2c = np.linalg.norm(obs[..., 7:10], axis=-1)
    pre = (g2c > 0.03) & (opening > 0.07)           # approach, hand open, far from cube
    lifted = cz > 0.04
    near = (~pre) & (~lifted)
    for ph, m in [('pre-contact', pre), ('near/grasp', near), ('lifted', lifted)]:
        if m.sum() == 0: continue
        s = f'{tag:6s} {ph:11s} n={int(m.sum()):6d} | mean|d arm| {np.abs(d[m][:, :7]).mean():.4f} | mean d a1,a3,a5 {d[m][:,1].mean():+.3f} {d[m][:,3].mean():+.3f} {d[m][:,5].mean():+.3f} | a7>0 {np.mean(a0[m][:,7]>0):.3f} -> {np.mean(a1[m][:,7]>0):.3f} | a7 mean {a0[m][:,7].mean():+.3f} -> {a1[m][:,7].mean():+.3f}'
        print(s); out.append(s)
    # check the recorded actions equal original policy output
    print(f'{tag}: max |recorded action - original policy| = {np.abs(D["actions"] - a0).max():.2e} | success rate recorded {D["success"].mean():.2f}')

with open('/work/notes.md', 'a') as fh:
    fh.write('\n## Run 80-81: final integrity checks\n')
    fh.write('- Run 80: grasp-formation window (t=84..110): off-centre clamps ep6/16/18 drive -0.107/-0.215/-0.160 -> +0.062/+0.070/+0.062; clean grasps |d arm a| 0.01-0.07; train median 0.030.\n')
    fh.write('- Run 81: /work/edited == /work/best_2 checked; phase table:\n')
    for s in out: fh.write('  ' + s + '\n')
```