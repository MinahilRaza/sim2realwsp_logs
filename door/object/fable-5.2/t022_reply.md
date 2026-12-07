HYPOTHESIS: The target handle lever is about 70% of the training size (about 45 mm shorter, tip 20 mm before the handle site) while handle_pos is unchanged, so the policy's palm lands beyond the lever tip, the fingers no longer straddle and hook the lever, and the hand slides off before the latch releases.

Run 21 gives a clear dose-response inside the target data. How far the handle turns correlates with the hand's along-lever position (r = -0.77, more inboard turns further) and with its distance from the lever along the door normal (r = 0.88). The one target episode that looks like training (episode 1: hand at -22 to -16 mm, fingers 53 mm apart astride the lever) succeeds, and the single training failure with a partial turn had its hand 4-10 mm beyond the nominal tip. In training successes the hand sits 7-46 mm inboard of the tip; in target failures it is 28-40 mm outboard of the short lever's tip with the fingers closing on nothing. So the placement must move about 45 mm toward the latch axis to restore the training geometry relative to the tip. The shift direction depends on door yaw, hinge angle and handle angle, so the remaining design question is how to express it linearly in the observations. I will check which pieces are available: the vertical part is exactly linear in handle_z minus door_z, while the horizontal part needs the door yaw, so I will test how well yaw can be recovered from door_pos and what error each linear approximation leaves over all recorded states.

```python
# geometry bookkeeping for every training / target state
def geom(D, n):
    o = D['obs'][:n]
    v = o[:, 0, 3:6] - o[:, 0, 0:3]; psi0 = np.arctan2(v[:, 1], v[:, 0]) - PHI0            # door yaw (latch-frame x axis angle) per episode
    psi = psi0[:, None] + o[:, :, 6]; q = o[:, :, 13]
    u = np.stack([np.cos(psi), np.sin(psi), np.zeros_like(psi)], -1); nrm = np.stack([-np.sin(psi), np.cos(psi), np.zeros_like(psi)], -1)
    lever = np.cos(q)[..., None] * u + np.sin(q)[..., None] * np.array([0, 0, -1.0])
    return psi0, psi, u, nrm, lever
psi0_tr, psi_tr, u_tr, n_tr, lev_tr = geom(TR, 100); psi0_tg, psi_tg, u_tg, n_tg, lev_tg = geom(TG, 20)
print('door yaw psi0: train mean %.4f std %.4f range [%.3f, %.3f]; target range [%.3f, %.3f]' % (psi0_tr.mean(), psi0_tr.std(), psi0_tr.min(), psi0_tr.max(), psi0_tg.min(), psi0_tg.max()))
# check lever model: S - P = 0.125*lever with P = D + R(psi) p0
p0 = np.array([-0.175, -0.10, -0.025])
P_tr = TR['obs'][:, :, 0:3] + p0[0] * u_tr + p0[1] * n_tr + np.array([0, 0, p0[2]])
print('max |S - P - 0.125*lever| (train):', np.abs(TR['obs'][:, :, 3:6] - P_tr - 0.125 * lev_tr).max())
# exact-linear vertical relation
print('max |(S_z - D_z + 0.025) + 0.125 sin q| :', np.abs(TR['obs'][:, :, 5] - TR['obs'][:, :, 2] + 0.025 + 0.125 * np.sin(TR['obs'][:, :, 13])).max())

# how much yaw information is in door_pos at t=0 (diagnostic of the environment only)
D0 = TR['obs'][:, 0, 0:2]
A = np.c_[D0, np.ones(100)]
coef, *_ = np.linalg.lstsq(A, psi0_tr, rcond=None)
print('yaw from door_pos(t=0) linear diagnostic: residual std %.4f rad (yaw std %.4f)' % ((A @ coef - psi0_tr).std(), psi0_tr.std()))
S0 = TR['obs'][:, 0, 3:5]
A2 = np.c_[S0 - D0, np.ones(100)]
coef2, *_ = np.linalg.lstsq(A2, psi0_tr, rcond=None)
print('yaw from (handle-door)(t=0): residual std %.5f rad' % ((A2 @ coef2 - psi0_tr).std()))
# placement statistics
print('door_pos xy at t=0: mean', D0.mean(0), 'std', D0.std(0), ' corr with yaw', np.corrcoef(D0[:, 0], psi0_tr)[0, 1], np.corrcoef(D0[:, 1], psi0_tr)[0, 1])
```