HYPOTHESIS: The target environment adds delta(t) = constant world-frame offset b ≈ (+0.015, +0.015, 0) m plus white noise (3 mm/axis) to the observed carton position; the policy is steered mainly through the milk_to_eef_pos inputs, where the offset appears as R(t)^T·b, so the hand is positioned ~2 cm off the real carton and the grasp fails or is delayed.

The first-layer recalibration works at the action level: with the orientation-aware version (d), the edited policy on offset-corrupted training states matches the original on clean states to rms 0.007 in joint actions (0.21 without a fix) and 0.05% gripper sign flips (3.6% without), and the same holds on recorded target states against exactly de-biased observations (0.006-0.007 versus 0.19). The constant-only version (b) leaves 0.05-0.06 and the downstream b2 shift (f) barely helps (0.12-0.14), because the needed correction depends on the state. Those two checks use my estimate of b in the reference, so I now want a check that does not: at step 0 the matched training and target episodes are in the identical physical state, so the edited policy on the target step-0 observation should reproduce the original policy's action on the training step-0 observation, and a sweep of the correction strength should have its minimum near 1. I will also look at the grasp geometry to make the failure mechanism concrete: where the carton really is in the gripper frame while the hand hovers before the grasp in target, compared with training at grasp.

```python
# CHECK 3 (independent of my reference): step 0..2 of matched episodes are (nearly) the same physical state.
# edited policy on TARGET obs  vs  original policy on matched TRAIN obs; sweep correction strength s (offset s*b)
OTm = OT[idx_tr]
a_tr0 = policy_act(W_orig, OTm[:, :3].reshape(-1, 64)).reshape(20, 3, 8)
print('CHECK 3: rms / max action difference at steps 0,1,2 between edited(target obs) and original(matched train obs)')
for s in [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]:
    Ws = build_input_fix(s * b_w, 'taylor', q0=q0, lam=s * lam)       # quadratic forms scale with b, so lam scales too
    a = policy_act(Ws, OG[:, :3].reshape(-1, 64)).reshape(20, 3, 8)
    d = a - a_tr0
    print(f'  strength {s:4.2f}: step0 rms {np.sqrt((d[:,0]**2).mean()):.4f} max {np.abs(d[:,0]).max():.3f} | step1 rms {np.sqrt((d[:,1]**2).mean()):.4f} | step2 rms {np.sqrt((d[:,2]**2).mean()):.4f}')
# noise floor: original policy on train step-0 obs + pure 3mm noise (no offset)
rngn = np.random.default_rng(2)
nf = []
for rep in range(20):
    On = corrupt(OTm[:, :1], b=np.zeros(3), noise_std=0.003, rng=rngn)
    nf.append(policy_act(W_orig, On.reshape(-1, 64)) - a_tr0[:, 0])
print('  expected floor from 3 mm noise alone at step 0: rms', np.sqrt((np.array(nf)**2).mean()))

# direction check at step 0: sweep the direction of a 2.12 cm offset in the xy plane
print('\ndirection sweep at step 0 (|b| = 2.12 cm): rms action difference')
for ang in range(0, 360, 45):
    bb = 0.0212 * np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang)), 0])
    Ws = build_input_fix(bb, 'taylor', q0=q0)
    d = policy_act(Ws, OG[:, 0]) - a_tr0[:, 0]
    print(f'  angle {ang:3d} deg: {np.sqrt((d**2).mean()):.4f}')

# Failure mechanism: carton position in the gripper frame at first grasp (train) vs. while hovering before grasp (target)
g_tr = [(i, first_grasp[i]) for i in range(E) if first_grasp[i] > 0]
m_tr_grasp = np.array([OT[i, g + 1, me] for i, g in g_tr if g + 1 < T])
print('\nTRAIN: carton centre in gripper frame at first grasp: mean', m_tr_grasp.mean(0), 'std', m_tr_grasp.std(0))
print('       10/50/90 pct of y (finger-closing axis):', np.percentile(m_tr_grasp[:, 1], [10, 50, 90]), ' of x:', np.percentile(m_tr_grasp[:, 0], [10, 50, 90]))
print('TARGET, steps where hand is low and close before the first grasp (observed |m2e_xy| < 4 cm):')
obs_m = OG[:, :, me]; tru_m = OG_deb[:, :, me]
for j in range(20):
    hov = pre_g[j] & (np.linalg.norm(obs_m[j, :, :2], axis=1) < 0.04) & (np.arange(T) > 20)
    if hov.sum() > 3:
        print(f'  seed {int(tg["seed"][j]):2d} succ={bool(tg["success"][j])!s:5s} n={hov.sum():3d} observed xyz {obs_m[j][hov].mean(0)}  true xyz {tru_m[j][hov].mean(0)}  |true xy| {np.linalg.norm(tru_m[j][hov][:, :2], axis=1).mean()*100:.1f} cm')
```