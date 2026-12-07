HYPOTHESIS: The target handle lever is about 70% of the training size (about 45 mm shorter, tip 20 mm before the handle site) while handle_pos is unchanged, so the policy's palm lands beyond the lever tip, catches only its end, and slides off before the latch releases.

Run 18 shows the counterfactual tool is consistent (zero displacement changes observations by 1.5e-4 at most) and that the original policy servoes the hand along the lever: the commanded along-lever velocity falls from +13 to -8 mm/step in the approach phase and from +22 to -25 mm/step in the turn phase as the hand is displaced from -45 to +45 mm. So the placement target is an attractor defined by the observations. I can now test candidate input transformations in an "equivariance" check: with the hand placed 45 mm inboard along the lever (the right place for the short lever), a good edit makes the policy command the same hand twist and gripper action as the original policy at the undisplaced state. I will compare three ways of injecting the virtual shift (handle inputs only; handle_to_eef only; a "virtual hand" shift of both relative vectors and eef_pos), using the exact geometric shift for now, and report the residual command error and the implied shift of the placement attractor per phase.

```python
def apply_inject(O, delta, mode):
    O2 = O.copy()
    if mode == 'T1 HP+H2E':
        O2[:, 3:6] += delta; O2[:, 10:13] += delta
    elif mode == 'T3 H2E':
        O2[:, 10:13] += delta
    elif mode == 'T2 H2E+D2E-EEF':
        O2[:, 10:13] += delta; O2[:, 7:10] += delta; O2[:, 49:52] -= delta
    elif mode == 'T4 HP+H2E+D2E-EEF':
        O2[:, 3:6] += delta; O2[:, 10:13] += delta; O2[:, 7:10] += delta; O2[:, 49:52] -= delta
    elif mode == 'T5 H2E+D2E':
        O2[:, 10:13] += delta; O2[:, 7:10] += delta
    elif mode == 'none':
        pass
    return O2
def twist_of(O_net, O_true):
    # action from network inputs O_net, converted with the Jacobian of the TRUE arm configuration O_true
    a = policy_act(W, O_net); J, _, _ = jac6(O_true[:, 14:21])
    return np.einsum('nij,nj->ni', J, 0.05 * a[:, :7]), a
SHIFT = 0.045
SG = np.array([-0.075, -0.06, -0.045, -0.03, -0.015, 0.0, 0.015])
modes = ['none', 'T3 H2E', 'T1 HP+H2E', 'T5 H2E+D2E', 'T2 H2E+D2E-EEF', 'T4 HP+H2E+D2E-EEF']
for pname, mask in phases.items():
    sel = sample_phase(mask, n=1200); O = obs_tr[sel[:, 0], sel[:, 1]]
    l = LEV[sel[:, 0], sel[:, 1]]; nn = NRM[sel[:, 0], sel[:, 1]]; up = np.cross(l, nn)
    tw0, a0 = twist_of(O, O)
    ref_rms = np.sqrt((tw0[:, :3] ** 2).sum(1).mean()) * 1000
    print(f'\n=== {pname}: original commanded speed rms {ref_rms:.1f} mm/step')
    CF = {s: cf_obs(O, s * l) for s in SG}
    for mode in modes:
        delta = -SHIFT * l                                   # exact virtual-site shift (45 mm toward the latch axis along the lever)
        vl = []
        for s in SG:
            tw, a = twist_of(apply_inject(CF[s], delta, mode), CF[s])
            vl.append(((tw[:, :3] * l).sum(1) - (tw0[:, :3] * l).sum(1)).mean() * 1000)
            if abs(s + SHIFT) < 1e-9:
                e_pos = np.sqrt(((tw[:, :3] - tw0[:, :3]) ** 2).sum(1).mean()) * 1000
                e_rot = np.sqrt(((tw[:, 3:] - tw0[:, 3:]) ** 2).sum(1).mean())
                e_g = np.abs(a[:, 7] - a0[:, 7]).mean()
                e_up = ((tw[:, :3] * up).sum(1) - (tw0[:, :3] * up).sum(1)).mean() * 1000
                e_n = ((tw[:, :3] * nn).sum(1) - (tw0[:, :3] * nn).sum(1)).mean() * 1000
        vl = np.array(vl)
        # attractor shift: s where along-lever velocity mismatch crosses zero (vl decreases with s)
        sstar = np.interp(0.0, vl[::-1], SG[::-1]) if (vl.max() > 0 and vl.min() < 0) else np.nan
        print(f'  {mode:20s} at s=-45mm: cmd err rms {e_pos:5.1f} mm/step (rot {e_rot:.3f} rad/step), mean d_up {e_up:6.1f} d_normal {e_n:6.1f}, |d a7| {e_g:.2f} | attractor shift s* = {sstar*1000:6.1f} mm')
```