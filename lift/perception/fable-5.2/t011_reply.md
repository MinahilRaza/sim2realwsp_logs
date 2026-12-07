HYPOTHESIS: The target environment's cube sensor reads the cube position with a constant +1.0 cm bias in x plus 3 mm white noise per axis; the bias enters the first layer through the cube_pos-x and gripper_to_cube-x columns, and because the policy follows the cube's x position only partially (grasp offset tracks cube x with correlation 0.76), the gripper lands roughly 0.6–0.7 cm further off-centre, pushing a fifth of grasps onto the pad edge where they slip.

The comparison favours the input-pathway correction clearly. With bias only, the b0 shift leaves a residual of 0.0000 against the intended action, the linearised b1 shift leaves 0.011 and the constant b2 shift leaves 0.034 of the original 0.059, because the bias effect depends on the state. Halving the cube-reading columns to damp noise is harmful: it distorts clean behaviour by 0.14, more than the bias itself. The offset analysis adds a refinement: the grasp offset correlates strongly with the cube's initial x (0.76), so the edge grasps are the cubes nearest the robot, and the cube drifts outward on both sides while held (−1.4 mm for negative offsets, +3.4 mm for positive ones). That argues against over-correcting past the measured bias, since the positive side is not safer. Before saving, I want to look at the training failures that happen at well-centred grasps (episodes 37, 57, 65, 84), to check whether they involve a mechanism the sensor noise could trigger more often in the target, such as the gripper opening when the cube height reading dips. I will print their time course around the drop and test with forward passes how noise on the reading changes the gripper command in the steps just after lifting.

```python
o, a, L = tr['obs'], tr['actions'], tr['is_success'].astype(bool)
W = {n: load_original(n) for n in NAMES}

def show_tr(i, t0, t1, step=1):
    print('  t   cube_z  eef_z   g2c_x   g2c_y   g2c_z   gap     a7    cmd_dz[mm]')
    for t in range(t0, t1, step):
        print('  %3d %.4f %.4f %7.4f %7.4f %7.4f %.4f %5.2f  %+.2f' % (
            t, o[i, t, 2], o[i, t, 47], o[i, t, 7], o[i, t, 8], o[i, t, 9], o[i, t, 56] - o[i, t, 57], a[i, t, 7],
            ((0.05 * a[i, t, :7]) @ Jfit * 1e3)[2]))

for i in [37, 84]:
    idx = np.flatnonzero(L[i]); drop = np.flatnonzero(L[i, :-1] & ~L[i, 1:])
    print('\n=== train episode %d: first lift %d, drops at %s, success %d' % (i, idx[0], drop, tr['success'][i]))
    show_tr(i, drop[0] - 12, drop[0] + 5)

# gripper command statistics in the window before a drop vs ordinary holding (training)
def a7_window(i, t, n=12):
    return (a[i, t - n:t, 7] < 0).mean()
pre_drop = []; ordinary = []
for i in range(100):
    drop = np.flatnonzero(L[i, :-1] & ~L[i, 1:])
    for t in drop:
        if t > 20: pre_drop.append(a7_window(i, t))
    idx = np.flatnonzero(L[i])
    for t in idx[30::25]:
        if L[i, t - 12:t].all() and (len(drop) == 0 or np.abs(drop - t).min() > 30): ordinary.append(a7_window(i, t))
print('\nfraction of "open" commands (a7<0) in the 12 steps before a drop: %.3f (n=%d) ; in ordinary holding windows: %.3f (n=%d)' % (
    np.mean(pre_drop), len(pre_drop), np.mean(ordinary), len(ordinary)))

# how does the gripper respond to the command sign? finger gap change per step vs a7 sign, when fingers are free (far from cube)
dfar = np.linalg.norm(o[..., 7:10], axis=2) > 0.10
gapv = (o[:, 1:, 56] - o[:, 1:, 57]) - (o[:, :-1, 56] - o[:, :-1, 57])
m = dfar[:, :-1]
print('finger gap change per step while far from cube: a7>0: %+.5f m  a7<0: %+.5f m ; corr(gap change, a7 value | a7>0) %.2f' % (
    gapv[m & (a[:, :-1, 7] > 0)].mean() if (m & (a[:, :-1, 7] > 0)).any() else np.nan,
    gapv[m & (a[:, :-1, 7] < 0)].mean(), 0.0))

# noise sensitivity of the gripper command right after lifting and during holding: P(a7<0) clean vs noisy reading
rng = np.random.default_rng(3)
Oh = o[L]
a_clean = policy_act(W, Oh)[:, 7]
a_noisy = np.stack([policy_act(W, corrupt(Oh, 0.0, 0.003, rng))[:, 7] for _ in range(5)])
a_noisy6 = np.stack([policy_act(W, corrupt(Oh, 0.0, 0.006, rng))[:, 7] for _ in range(5)])
print('\nwhile lifted (train obs, n=%d): P(a7<0) clean %.4f | 3 mm noise %.4f | 6 mm noise %.4f ; mean a7 clean %.3f, 3 mm %.3f, 6 mm %.3f' % (
    len(Oh), (a_clean < 0).mean(), (a_noisy < 0).mean(), (a_noisy6 < 0).mean(), a_clean.mean(), a_noisy.mean(), a_noisy6.mean()))
# sensitivity of a7 and commanded dz to each noise axis separately (1-sigma, lifted phase)
for k, ax in enumerate('xyz'):
    O2 = Oh.copy(); O2[:, k] += 0.003; O2[:, 7 + k] += 0.003
    a2 = policy_act(W, O2); a1 = policy_act(W, Oh)
    print('  +3 mm on %s reading: mean change a7 %+.3f, cmd eef d(x,y,z) %s mm/step' % (ax, (a2[:, 7] - a1[:, 7]).mean(),
          (((0.05 * (a2 - a1)[:, :7]) @ Jfit) * 1e3).mean(0).round(3)))
```