HYPOTHESIS: The target handle lever is about 70% of the training size (about 45 mm shorter, tip 20 mm before the handle site) while handle_pos is unchanged, so the policy's palm lands beyond the lever tip, the fingers no longer straddle and hook the lever, and the hand slides off before the latch releases.

Run 24 shows that blending in the exact-at-rest relation lowers the mean shift error from about 4.8 mm to about 3 mm and the typical worst case from 9 mm to 6-7 mm for w around 0.3-0.5. The exception is the training "approach" bin, where the maximum grows with w (up to 20 mm at w = 1), so some states in that bin violate the blend's assumptions. Before deciding between the simple fixed-yaw form and a blend, I need to see what those outlier states are (negative handle angles after a bump, or a part-open door with the handle released) and how common they are, because a correction that is accurate on the nominal path but wrong in recoverable off-nominal states would hurt robustness. I will list the worst states for w = 0.5 and w = 1 with their handle angle, hinge angle, episode and step.

```python
def shift_err_states(D, lev, w):
    O = D['obs']; n_ep = O.shape[0]; L, c0 = shift_linear_map2(1.0, w)
    err = (O.reshape(-1, 64) @ L.T + c0).reshape(n_ep, 500, 3) + 0.045 * lev
    return np.linalg.norm(err, axis=-1) * 1000
for w in (0.5, 1.0):
    E = shift_err_states(TR, lev_tr, w)
    q = TR['obs'][:, :, 13]; h = TR['obs'][:, :, 6]
    m = (q < 0.1) & (h < 0.05)
    Em = np.where(m, E, -1)
    idx = np.dstack(np.unravel_index(np.argsort(-Em.ravel())[:400], Em.shape))[0]
    eps_ = np.unique(idx[:, 0])
    print(f'w={w}: worst approach-bin states come from episodes {eps_.tolist()}; success flags {[int(TR["success"][e]) for e in eps_]}')
    for e, t in idx[:6]:
        print(f'    ep {e} t {t}: err {E[e, t]:.1f} mm, q {q[e, t]:.3f}, hinge {h[e, t]:.3f}, yaw dev {psi0_tr[e]-PSIBAR:+.3f}')
    # error vs q and hinge in that bin
    for lo, hi in ((-0.3, -0.05), (-0.05, 0.02), (0.02, 0.1)):
        mm = m & (q >= lo) & (q < hi)
        if mm.sum(): print(f'    q in [{lo},{hi}): n={mm.sum()}, mean err {E[mm].mean():.1f}, max {E[mm].max():.1f}; hinge<0.005: max {E[mm & (h < 0.005)].max() if (mm & (h<0.005)).any() else float("nan"):.1f}; hinge>=0.005: n={(mm & (h>=0.005)).sum()} max {E[mm & (h >= 0.005)].max() if (mm & (h>=0.005)).any() else float("nan"):.1f}')
print('\nrange of handle q in train:', TR['obs'][:, :, 13].min(), TR['obs'][:, :, 13].max(), ' target:', TG['obs'][:, :, 13].min(), TG['obs'][:, :, 13].max())
print('states with q<0.1 and hinge>0.02: train', ((TR['obs'][:, :, 13] < 0.1) & (TR['obs'][:, :, 6] > 0.02)).sum(), 'target', ((TG['obs'][:, :, 13] < 0.1) & (TG['obs'][:, :, 6] > 0.02)).sum())
```