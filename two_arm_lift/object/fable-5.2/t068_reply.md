HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m), so its handles and rim sit about 2.8 cm higher and 1.4 cm further out and its body is 2.8 cm wider; the policy's approach is one fixed diagonal motion timed for the training geometry, so it reaches bar-top height while still about 5 cm inside the handle, lands a finger on the rim or bar top and stalls; at steep positive yaw robot1's learned grasp spot beside the pot body is additionally blocked by the wider body; and the absolute hold height leaves a thinner lift margin.

Run 67 shows something I need to understand before trusting the saved edit. In the recorded late-recovery states the edited shoulder command is 0.7 to 1.3 lower than the original even where the phase projection is zero (for example seed 4 robot1, steps 125 to 260: projection 0.00, shoulder +0.3 originally, -0.6 with the edit). That shift therefore comes from component B, not from the delay. In those un-grasped states at handle height B also raises the gripper command (+0.1 to about +0.4), so the policy would close sooner and pull up. This is either correct, if B makes the policy act as it would on a training pot in the same relative situation, or an artefact of B's fixed linearised joint shift being inconsistent with the true arm posture. I test which by comparing B against the exact construction it approximates: for target states of several kinds (early approach, near the handle without grasp, grasping on the table, hold), I compute the original network's action on the exactly shifted virtual training state (true inverse kinematics, 2.8 cm lower) and compare it with B's action on the raw target state. If the two agree within about 0.2 on the shoulder and gripper channels, B is a faithful re-reading and the -0.7 shift is what the training policy would do. Large disagreement means B needs a better joint shift.

```python
for n in ['virt_zonly', 'virt_exact']:
    try: print(f'===== {n} =====\n{inspect.getsource(globals()[n])[:1500]}\n')
    except Exception as ex: print(n, 'no source', ex)
def exact_z_virtual(obs, dz=0.028, dpot=0.014):
    """exact vertical re-reading: pot centre -dpot, handles -dz, both grippers displaced -dz with true IK (all dependent fields), g2h unchanged"""
    o = obs.copy().astype(float)
    g0 = o[..., 13:16].copy(); g1 = o[..., 16:19].copy()
    o[..., 2] -= dpot; o[..., 9] -= dz; o[..., 12] -= dz
    for r in (0, 1):
        o = move_robot(o, r, np.array([0, 0, -dz]))
    o[..., 13:16] = g0; o[..., 16:19] = g1
    return o
rng = np.random.default_rng(2)
z0_ = rel_path(obs_tg.astype(float), 0, 0.084)[..., 2]; z1_ = rel_path(obs_tg.astype(float), 1, 0.084)[..., 2]
tt_ = np.arange(500)[None, :] * np.ones((20, 1))
sets_ = {
    'early approach t3-12': (tt_ >= 3) & (tt_ <= 12),
    'near handle, r0 ungrasped (|z|<8mm)': (~g_tg[:, :, 0]) & (np.abs(z0_) < 0.008),
    'near handle, r1 ungrasped (|z|<8mm)': (~g_tg[:, :, 1]) & (np.abs(z1_) < 0.008),
    'both grasped, pot on table': M_tg['grasp'], 'lift': M_tg['lift'], 'hold': M_tg['hold'],
    'stalled on rim (r0 ungrasped, z 15-25mm, t>40)': (~g_tg[:, :, 0]) & (z0_ > 0.015) & (z0_ < 0.025) & (tt_ > 40)}
names_j = ['sh0', 'grip0', 'sh1', 'grip1']; idx_j = [1, 7, 9, 15]
for lab, m_ in sets_.items():
    X_ = obs_tg[m_]
    if len(X_) > 500: X_ = X_[rng.choice(len(X_), 500, replace=False)]
    pB = preclip_of(W_B, X_); pO = preclip_of(W_orig, X_); pV = preclip_of(W_orig, exact_z_virtual(X_))
    sv = s_sig(X_.astype(float)); pVs = preclip_of(W_orig, exact_z_virtual(X_, dz=0.028 * np.median(sv), dpot=0.014 * np.median(sv)))
    print(f'{lab} (n={len(X_)}, s median {np.median(sv):.2f}):')
    print('    median pre-clip   orig: ' + ' '.join(f'{nm} {np.median(pO[:, j]):+.2f}' for nm, j in zip(names_j, idx_j)) + ' | B: ' + ' '.join(f'{nm} {np.median(pB[:, j]):+.2f}' for nm, j in zip(names_j, idx_j)) + ' | exact virtual (s-matched): ' + ' '.join(f'{nm} {np.median(pVs[:, j]):+.2f}' for nm, j in zip(names_j, idx_j)))
    print('    B minus exact (s-matched): ' + ' '.join(f'{nm} med {np.median((pB - pVs)[:, j]):+.2f} rms {np.sqrt(np.mean((pB - pVs)[:, j]**2)):.2f}' for nm, j in zip(names_j, idx_j)) + f' | all 16 outputs rms {np.sqrt(np.mean((pB - pVs)**2)):.2f}; orig minus exact rms {np.sqrt(np.mean((pO - pVs)**2)):.2f}')
```