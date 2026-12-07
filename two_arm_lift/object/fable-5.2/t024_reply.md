HYPOTHESIS: The target pot is larger (body half-size 0.084 m vs 0.07 m; rim and handle bars 2.8 cm higher, handles 1.4 cm farther from the centre), while the policy descends at a fixed rate set by a deeply saturated shoulder command timed for the training handle height, so its open fingers reach bar-top height about 10 steps too early, with the gripper still about 5 cm inside the handle bar, land on the rim or a bar and stay pressed there; the absolute hold height additionally leaves little lift clearance.

The decomposition shows the approach descent drive is not carried by a few units: 18-33 second-layer units are needed for 50-80% of the difference between approach and hold, so it is a distributed direction of the hidden state, not a handful of neurons. The shoulder cannot simply be weakened everywhere, because it supplies more than half of the upward motion in the lift phase (15.8 of 30 mm for robot0, 18.3 of 21.5 mm for robot1), although it contributes little in the final hold. The drive also barely depends on perceived height for robot0, so no re-reading of heights will slow it. Two things are worth establishing before designing the edit. First, what change of the approach motion is physically sufficient: I will test in the predictor an idealised reduction of only the vertical component of the clipped arm command (keeping horizontal motion and orientation), at a few strengths. Second, whether a single direction in the second hidden layer separates the free approach from later phases cleanly enough to carry a phase-specific change of the output weights: I will compute the mean-difference direction between approach and post-grasp states and look at how each phase projects on it.

```python
# (1) idealised counterfactual: scale only the vertical task-space component of the clipped arm command (orientation and horizontal kept)
def vert_scaled(fn, k):
    def f(o):
        a = np.clip(fn(o), -1, 1).copy()
        for r in (0, 1):
            q = o[:, F[f'robot{r}_joint_pos']]; Jp, Jr = jac_pos(q, r); J = np.concatenate([Jp, Jr], 1)
            Jpinv = np.swapaxes(J, 1, 2) @ np.linalg.inv(J @ np.swapaxes(J, 1, 2) + 1e-8 * np.eye(6))
            vz = np.einsum('nj,nj->n', Jp[:, 2, :], a[:, 8*r:8*r+7])
            a[:, 8*r:8*r+7] -= (1 - k) * Jpinv[:, :, 2] * vz[:, None]
        return np.clip(a, -1, 1)
    return f
print('counterfactual: vertical component of clipped arm command scaled (both arms), TARGET starts, b=0.084')
for k in (0.6, 0.5, 0.4):
    P_v, A_v = free_rollout(vert_scaled(orig_fn, k), init_T, 80); _ = td_summary(f'orig vert x{k}', P_v, 0.084)
P_v5, _ = free_rollout(vert_scaled(orig_fn, 0.5), init_T, 80)
path_summary('target vert x0.5', P_v5, ts=(0, 10, 20, 30, 40, 50))

# (2) phase direction in h1: approach (t=3..18, all train episodes) vs post-grasp (t>=50, successful episodes)
m_app = H1_tr[:, 3:19].reshape(-1, 256).mean(0); m_post = H1_tr[tr_s][:, 50:].reshape(-1, 256).mean(0)
e_dir = (m_app - m_post); e_norm = np.linalg.norm(e_dir); e_dir = e_dir / e_norm
print(f'\n|m_app - m_post| = {e_norm:.2f} (of max {2*np.sqrt(256):.0f})')
proj = (H1_tr - m_post) @ e_dir / e_norm          # 0 at post mean, 1 at approach mean
for name, sl, sel in (('approach t=3..18', slice(3, 19), np.arange(100)), ('t=19..24', slice(19, 25), np.arange(100)), ('t=25..30', slice(25, 31), np.arange(100)), ('t=31..40', slice(31, 41), np.arange(100)),
                      ('t=41..50', slice(41, 51), np.arange(100)), ('lift t=50..90', slice(50, 91), tr_s), ('hold t=300..', slice(300, 500), tr_s), ('t=0..2', slice(0, 3), np.arange(100))):
    p = proj[sel][:, sl].ravel(); print(f'  train {name:18s}: projection pct 1/10/50/90/99: {np.percentile(p, [1, 10, 50, 90, 99]).round(2)}')
H1_tg = policy_forward(W_orig, obs_tg.reshape(-1, 119))[4].reshape(20, 500, 256); proj_tg = (H1_tg - m_post) @ e_dir / e_norm
print('  target approach t=3..12        :', np.percentile(proj_tg[:, 3:13], [1, 10, 50, 90, 99]).round(2))
print('  target fail stall t=30..200    :', np.percentile(proj_tg[fail_i][:, 30:201], [1, 10, 50, 90, 99]).round(2))
print('  target succ hold t=300..       :', np.percentile(proj_tg[succ_i][:, 300:], [1, 10, 50, 90, 99]).round(2))
# how much of each output's approach-vs-post difference is this direction by construction, and the readout weight along it
print('  readout of each output along the direction, W2 @ e * |m_app-m_post| (= mean pre-clip difference approach - post):', (W2o @ e_dir * e_norm).round(2))
```