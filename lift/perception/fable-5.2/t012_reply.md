HYPOTHESIS: The target environment's cube sensor reads the cube position with a constant +1.0 cm bias in x plus 3 mm white noise per axis; the bias enters the first layer through the cube_pos-x and gripper_to_cube-x columns and, because the policy follows cube x only partially, shifts the grasp roughly 0.6–0.7 cm off-centre so that a fifth of grasps sit on the pad edge and slip, while the noise leaves the gripper command and the mean actions unchanged.

The centred-grasp training failures turn out to be a different, pre-existing weakness: in episodes 37 and 84 the cube hangs 1.5 to 2.3 cm below the grip point, held at the finger tips, and is lost from there. Drops are not caused by "open" commands, which are rarer just before a drop (11%) than in ordinary holding (19%). Noise does not change the gripper command either: the share of open commands while lifted stays at 18.6% clean, 18.5% with 3 mm noise and 18.9% with 6 mm. One thing stands out, though: the policy reacts far more strongly to the y reading than to x or z, commanding 9.4 mm per step of sideways motion for a 3 mm y error against 0.8 mm for x. So if the noise shakes the arm anywhere, it is in y. I will measure that directly using the end-effector position, which is noise-free in both environments: step-to-step movement and high-frequency wobble per axis while the cube is lifted and during the approach, target against the matched training episodes. If the target's wobble is only slightly higher, I will leave the noise alone and save the bias correction; if it is several times higher in y, a targeted damping of the y pathway deserves a look.

```python
ot, og = tr['obs'], tg['obs']
Lt, Lg = tr['is_success'].astype(bool), tg['is_success'].astype(bool)

def eef_motion(o, L):
    L2 = L[:, 1:] & L[:, :-1]
    de = np.diff(o[..., 45:48], axis=1)
    step = np.abs(de)[L2].mean(0) * 1e3                          # mean |step| per axis [mm]
    # high-frequency wobble: second difference (removes slow drift)
    L3 = L[:, 2:] & L[:, 1:-1] & L[:, :-2]
    dd = np.diff(o[..., 45:48], n=2, axis=1)
    wob = np.sqrt((dd ** 2)[L3].mean(0)) * 1e3
    return step, wob
for name, o, L in [('train[0:20] lifted', ot[:20], Lt[:20]), ('train(100) lifted', ot, Lt), ('target lifted', og, Lg)]:
    s, w = eef_motion(o, L)
    print('%-20s mean |eef step| x,y,z [mm]: %s   rms 2nd difference x,y,z [mm]: %s' % (name, s.round(3), w.round(3)))

# approach / grasp phase (steps 40..95, before lift)
def win(o, L, t0, t1):
    M = np.zeros_like(L); M[:, t0:t1] = True; M &= ~L
    return eef_motion(o, M)
for name, o, L in [('train[0:20] steps 40-95', ot[:20], Lt[:20]), ('target steps 40-95', og, Lg)]:
    s, w = win(o, L, 40, 95)
    print('%-24s mean |eef step| x,y,z [mm]: %s   rms 2nd difference [mm]: %s' % (name, s.round(3), w.round(3)))

# eef lateral position spread while holding (per-episode sd of eef y and x over the lifted phase)
def hold_sd(o, L):
    return np.array([o[i, L[i], 45:48].std(0) for i in range(o.shape[0]) if L[i].sum() > 100]).mean(0) * 1e3
print('\nper-episode sd of eef position while lifted [mm] x,y,z: train[0:20] %s | train(100) %s | target %s' % (
    hold_sd(ot[:20], Lt[:20]).round(2), hold_sd(ot, Lt).round(2), hold_sd(og, Lg).round(2)))

# joint velocity and acceleration rms while lifted, per joint
for name, o, L in [('train(100)', ot, Lt), ('target', og, Lg)]:
    print('%-11s joint_vel rms %s' % (name, np.sqrt((o[L][:, 31:38] ** 2).mean(0)).round(3)))

# the bias-corrected candidate: what does it change on the recorded target observations, by phase?
WA = make_b0_fix(0.010); W = {n: load_original(n) for n in NAMES}
Og = og.reshape(-1, 60); ao, ae = policy_act(W, Og), policy_act(WA, Og)
dg = np.linalg.norm(og[..., 7:10], axis=2)
phg = {'reach': ((dg > 0.08) & ~Lg).reshape(-1), 'near': ((dg <= 0.08) & ~Lg).reshape(-1), 'lifted': Lg.reshape(-1)}
print('\nedit A minus original on recorded target observations:')
for name, m in phg.items():
    v = ((0.05 * (ae - ao)[m][:, :7]) @ Jfit) * 1e3
    print('  %-7s n=%5d  commanded eef d(x,y,z) change %s mm/step ; a7 change %+.3f ; a7<0 fraction %.3f -> %.3f' % (
        name, m.sum(), v.mean(0).round(2), (ae - ao)[m][:, 7].mean(), (ao[m][:, 7] < 0).mean(), (ae[m][:, 7] < 0).mean()))
```