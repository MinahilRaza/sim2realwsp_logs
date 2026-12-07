HYPOTHESIS: The target gripper moves about 3x slower (about 1.2 mm per finger per step, sign-of-command driven, versus about 3.7 mm in training), and the policy switches from "descend and close" to "lift and carry" at the same moment as in training (about 6 steps after the close command), so in the target environment it lifts and carries while the fingers are still 20–30 mm wider than the carton.

The seed-0 timeline shows both environments issuing the close command at step 72 and switching the arm to lifting at step 78 (joint 1 command flips from +1 to −1, joint 3 to −1), when the training opening is already 53 mm and closing fast, but the target opening is still 71 mm. In training the carton then rises with the hand; in target the hand moves away in y with the fingers still open, drags the carton and tips it. So the switch to lifting is not gated on the fingers having closed on the carton; it is either gated on something else (hand position relative to carton, or the fingers merely having started to close) or on finger velocity. To find out, I will run counterfactual forward passes on recorded observations around the grasp: replace only gripper_qpos (opening from 80 to 30 mm) and only gripper_qvel (0, −0.02, −0.06 m/s), and read how the lifting commands (joints 1, 3) and the gripper command change. If the arm commands flip sign as the opening crosses some value, the lift is triggered by finger opening and that pathway is where the fix belongs; if nothing changes, the fingers are not read at all for this decision.

```python
W = {n: load_original(n) for n in NAMES}

def cf_width_vel(obs, widths, vels):
    """obs: (64,) one observation. Returns pre-clip outputs for each (width, vel) combination."""
    res = np.zeros((len(widths), len(vels), 8))
    for a, w in enumerate(widths):
        for b, v in enumerate(vels):
            o = obs.copy()
            o[60] = w / 2; o[61] = -w / 2
            o[62] = v; o[63] = -v
            res[a, b] = policy_forward(W, o[None])[5][0]
    return res

widths = np.array([0.080, 0.075, 0.070, 0.065, 0.060, 0.055, 0.050, 0.045, 0.040, 0.035, 0.030])
vels = np.array([0.0, -0.02, -0.06])   # finger-1 velocity (negative = closing)

j = 0; i = idx_tr[j]
for nm, O, e in [('TRAIN seed0', O_tr, i), ('TARGET seed0', O_tg, j)]:
    for t in [72, 76, 78, 80, 84]:
        o = O[e, t]
        res = cf_width_vel(o, widths, vels)
        print(f'\n{nm} t={t}: actual width {finger_width(o)*1000:.1f} mm, actual qvel {o[62]:+.4f},{o[63]:+.4f}; actual pre-clip out {policy_forward(W, o[None])[5][0]}')
        print('  width(mm):      ' + ' '.join(f'{w*1000:6.0f}' for w in widths))
        for b, v in enumerate(vels):
            for dim in [1, 3, 7]:
                print(f'  vel {v:+.2f} a{dim}:   ' + ' '.join(f'{x:6.2f}' for x in res[:, b, dim]))
```