HYPOTHESIS: The target environment's cube sensor reads the cube position with a constant +1.0 cm bias in world x plus 3 mm white noise per axis; the bias enters the first layer through the cube_pos-x and gripper_to_cube-x columns and shifts the grasp roughly 0.6–0.7 cm off-centre so that a fifth of grasps sit on the pad edge and slip, while the noise only adds sub-millimetre sideways wobble.

The noise does reach the arm, but weakly: while lifted, the end-effector's sideways step is 0.62 mm in the target against 0.40 mm in training, and the high-frequency wobble in y is 0.94 mm against 0.71 mm; x and z barely change. That is a 30–55% increase on a sub-millimetre motion, corresponding to accelerations far below gravity, so I do not think it loosens grasps, and damping the y pathway would alter clean behaviour I cannot test in closed loop. On the recorded target observations the bias correction changes the commands in the expected direction in all phases: about 2.6 mm per step less +x motion near the cube, 1.3 mm per step more descent, and a stronger closing command, with open commands while lifted falling from 18.5% to 15.7%. Two loose ends remain before saving. First, the bias frame: if it were fixed to the cube instead of the world, it would rotate with the cube's yaw, so I will check the per-episode bias vector against yaw. Second, robustness to my estimate of the bias: I will compute the residual action error for corrections of 8, 10 and 12 mm, and check whether wobble relates to drops across target episodes. Then I will save the 10 mm correction, verify the saved tensors, copy them to /work/best_1 and update the notes.

```python
import os, shutil
og = tg['obs']; ot = tr['obs']; Lg = tg['is_success'].astype(bool)
# ---- bias frame: per-episode pre-contact bias vector vs cube yaw ----
yaw = np.degrees(2 * np.arctan2(og[:, 0, 5], og[:, 0, 6]))
bx = np.array([(og[i, 3:60, 0] - ot[i, 5, 0]).mean() for i in range(20)])
by = np.array([(og[i, 3:60, 1] - ot[i, 5, 1]).mean() for i in range(20)])
print('cube yaw per target episode [deg]:', yaw.round(0))
print('bias x [mm]:', (bx * 1e3).round(1)); print('bias y [mm]:', (by * 1e3).round(1))
print('yaw range %.0f..%.0f deg ; corr(bias_y, sin yaw) %.2f ; a cube-fixed 10 mm bias would give |bias_y| up to %.1f mm, observed max %.1f mm' % (
    yaw.min(), yaw.max(), np.corrcoef(by, np.sin(np.radians(yaw)))[0, 1], 10 * np.abs(np.sin(np.radians(yaw))).max(), np.abs(by).max() * 1e3))

# ---- wobble vs drops across target episodes ----
wob = []
for i in range(20):
    L = Lg[i]; dd = np.diff(og[i, :, 46], n=2); L3 = L[2:] & L[1:-1] & L[:-2]
    wob.append(np.sqrt((dd[L3] ** 2).mean()) * 1e3 if L3.sum() > 20 else np.nan)
wob = np.array(wob); dropped = sg.drops.values > 0
print('\nrms y wobble while lifted [mm]: episodes with a drop %.3f (n=%d) vs without %.3f (n=%d)' % (
    np.nanmean(wob[dropped]), dropped.sum(), np.nanmean(wob[~dropped]), (~dropped).sum()))

# ---- sensitivity to the bias estimate: residual vs intended action for several correction sizes ----
W = {n: load_original(n) for n in NAMES}
Ot = tr['obs'].reshape(-1, 60); A0 = policy_act(W, Ot)
rng = np.random.default_rng(4); Ob = corrupt(Ot, 0.010, 0.0, rng)
print('\nresidual rms vs intended action on bias-corrupted training obs, for different correction sizes:')
for dl in [0.0, 0.006, 0.008, 0.009, 0.010, 0.011, 0.012, 0.014]:
    print('  correction %4.1f mm: residual %.4f' % (dl * 1e3, np.sqrt(((policy_act(make_b0_fix(dl), Ob) - A0) ** 2).mean())))

# ---- save edit A ----
WA = make_b0_fix(0.010)
save_edit('b0', WA['b0'])
print('\nedited tensors:', edited())
Wcur = current_weights()
print('saved b0 equals candidate:', np.array_equal(Wcur['b0'], WA['b0']), '| other tensors unchanged:',
      all(np.array_equal(Wcur[n], load_original(n)) for n in NAMES if n != 'b0'))
Og = og.reshape(-1, 60); Ogd = Og.copy(); Ogd[:, 0] -= 0.010; Ogd[:, 7] -= 0.010
print('saved policy on target obs vs original on de-biased obs: max diff %.2e' % np.abs(policy_act(Wcur, Og) - policy_act(W, Ogd)).max())
if os.path.exists('/work/best_1'): shutil.rmtree('/work/best_1')
shutil.copytree('/work/edited', '/work/best_1')
print('copied to /work/best_1:', os.listdir('/work/best_1'))

with open('/work/notes.md', 'a') as f:
    f.write("""
## Runs 9-13
- Edit A checks: (1) edited(target obs) == original(de-biased target obs), max diff 4e-8 on 10,000 obs. (2) synthetic bias+noise on
  train obs: max mean action shift 0.05-0.09 -> 0.001-0.003 in all phases, remaining spread is noise only. (3) sweep moved by exactly 10 mm.
- Alternatives (bias-only residual rms vs intended action; original 0.059): A b0 shift 0.0000; C linearised b1 shift 0.011;
  B constant b2 shift 0.034; E A+halved cube columns 0.138 (distorts clean behaviour) -> A chosen.
- Grasp offset correlates with cube x0 (r=0.76): policy follows cube x only partially (gain ~0.57), so 1 cm bias -> ~0.6-0.7 cm grasp shift
  (matched episodes: -0.72 +- 0.16 cm). Cube drifts outward on both sides while held -> no over-correction beyond the measured bias.
- Noise: no mean action shift, P(a7<0) while lifted 18.6% clean / 18.5% at 3 mm / 18.9% at 6 mm. End-effector y wobble while lifted
  0.94 mm vs 0.71 mm (sub-mm). Left unedited: damping the y pathway changes clean behaviour and cannot be tested in closed loop.
- Training failures at centred grasps (ep 37, 84) are fingertip grasps (cube 1.5-2.3 cm below grip point), pre-existing, unrelated.
## CURRENT BEST = edit A, saved in /work/edited and /work/best_1 (run 13): b0 <- b0 - 0.010*(W0[:,0]/sd0 + W0[:,7]/sd7)
""")
```