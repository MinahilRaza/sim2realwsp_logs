HYPOTHESIS: The target environment's cube sensor reads the cube position with a constant +1.0 cm bias in x plus 3 mm white noise per axis; the bias enters the first layer through the cube_pos-x and gripper_to_cube-x input columns and makes the policy command extra +x motion, slower descent and weaker closing near the cube, so grasps end up about 1 cm off-centre and a fifth of them sit on the pad edge and slip.

The sweep confirms the pathway causally and with a dose response: shifting the x reading from −20 to +20 mm moves the commanded gripper x motion monotonically from +0.1 to +9.9 mm per step, and at +10 mm it also cuts the descent from 3.5 to 2.4 mm per step and halves the closing command (0.19 to 0.09). Both input columns contribute, cube_pos x about 70% and gripper_to_cube x about 30%. Matched episodes show the true grasp offset shifted by −0.72 ± 0.16 cm, consistent with the 1 cm sensor bias, and lifts start about 6 steps later in the target, which fits the slower descent and closing. Because the first layer is linear in the reading and no input is clipped, the bias can be cancelled exactly by moving b0 along the direction through which the x reading enters: b0 ← b0 − 0.010·(W0[:,0]/σ0 + W0[:,7]/σ7). My offline checks, stated before saving: (1) on all 10,000 recorded target observations the edited policy must equal the original policy applied to de-biased observations, to rounding error; (2) on training observations corrupted with synthetic bias and noise, the mean action shift relative to clean must vanish in every phase, leaving only the noise spread; (3) the sweep's zero point must move by exactly 10 mm. I will compute this candidate in memory, run the checks, and write the notes file; I will save it only after comparing alternatives.

```python
import os, shutil
W = {n: load_original(n) for n in NAMES}
sd = np.sqrt(NORM['obs_var'] + float(NORM['epsilon']))
DELTA = 0.010                                     # measured sensor bias in x [m]
bias_dir = W['W0'][:, 0] / sd[0] + W['W0'][:, 7] / sd[7]      # d pre0 / d(x reading error), per metre

def make_b0_fix(delta):
    Wn = {k: v.copy() for k, v in W.items()}
    Wn['b0'] = (W['b0'] - delta * bias_dir).astype(W['b0'].dtype)
    return Wn
WA = make_b0_fix(DELTA)
print('edit A: |delta b0| mean %.4f max %.4f ; |b0| mean %.4f ; units with |delta b0|>0.05: %d of 256' % (
    np.abs(WA['b0'] - W['b0']).mean(), np.abs(WA['b0'] - W['b0']).max(), np.abs(W['b0']).mean(), (np.abs(WA['b0'] - W['b0']) > 0.05).sum()))

# ---- check 1: exactness on recorded target observations ----
Og = tg['obs'].reshape(-1, 60)
Og_deb = Og.copy(); Og_deb[:, 0] -= DELTA; Og_deb[:, 7] -= DELTA
a_edit = policy_act(WA, Og); a_ref = policy_act(W, Og_deb); a_orig = policy_act(W, Og)
print('\ncheck 1: max |edited(target obs) - original(de-biased target obs)| = %.2e' % np.abs(a_edit - a_ref).max())
print('         recorded target actions reproduced by original weights: max diff %.2e' % np.abs(a_orig - tg['actions'].reshape(-1, 8)).max())
print('         mean |edited - original| on target obs per action:', np.abs(a_edit - a_orig).mean(0).round(3))

# ---- check 2: synthetic corruption of clean training observations ----
rng = np.random.default_rng(1)
Ot = tr['obs'].reshape(-1, 60); A0 = policy_act(W, Ot)
lifted = tr['is_success'].astype(bool); d = np.linalg.norm(tr['obs'][..., 7:10], axis=2)
phases = {'reach': ((d > 0.08) & ~lifted).reshape(-1), 'near': ((d <= 0.08) & ~lifted).reshape(-1), 'lifted': lifted.reshape(-1)}
def corrupt(O, bias, sigma, rng):
    e = np.zeros((len(O), 3)); e[:, 0] += bias
    if sigma > 0: e += rng.normal(0, sigma, size=e.shape)
    O2 = O.copy(); O2[:, 0:3] += e; O2[:, 7:10] += e
    return O2
Oc = [corrupt(Ot, 0.010, 0.003, rng) for _ in range(6)]
Aorig_c = np.stack([policy_act(W, o) for o in Oc]); Aedit_c = np.stack([policy_act(WA, o) for o in Oc])
print('\ncheck 2 (bias+noise on training obs), per phase: [max |mean shift| over 8 actions, rms change averaged over actions]')
for name, m in phases.items():
    print('  %-7s original: %.3f, %.3f   edit A: %.3f, %.3f' % (name,
          np.abs((Aorig_c - A0)[:, m].mean((0, 1))).max(), np.sqrt(((Aorig_c - A0)[:, m] ** 2).mean((0, 1))).mean(),
          np.abs((Aedit_c - A0)[:, m].mean((0, 1))).max(), np.sqrt(((Aedit_c - A0)[:, m] ** 2).mean((0, 1))).mean()))

# ---- check 3: the sweep, original vs edited ----
sel = ((d < 0.06) & ~lifted); Osel = tr['obs'][sel]
print('\ncheck 3: commanded eef dx [mm/step] and mean a7 vs x-reading shift')
print(' shift[mm]   original dx  a7      edit A dx  a7')
for s in [-10, 0, 10, 20]:
    O2 = Osel.copy(); O2[:, 0] += s * 1e-3; O2[:, 7] += s * 1e-3
    ao, ae = policy_act(W, O2), policy_act(WA, O2)
    print('  %+4d       %+7.3f  %+.3f    %+7.3f  %+.3f' % (s, ((0.05 * ao[:, :7]) @ Jfit * 1e3)[:, 0].mean(), ao[:, 7].mean(),
                                                           ((0.05 * ae[:, :7]) @ Jfit * 1e3)[:, 0].mean(), ae[:, 7].mean()))

notes = """# notes.md
## Diagnosis (runs 1-8)
- Target: 16/20 success vs 19/20 for matched training episodes (train overall 91/100).
- Arm obs identical at step 0; cube_pos and gripper_to_cube_pos differ. g2c = cube_pos - eef_pos holds exactly in both envs.
- Pre-contact (cube at rest, truth from matched train episode): reading error mean (+10.0,-0.1,+0.2) mm, sd (3.0,2.9,3.0) mm,
  white (autocorr ~0), Gaussian, same in all 20 episodes, independent of cube position. cube_quat clean.
- Reward uses TRUE distance: bias recovered from rewards = (+9.8,-0.5,-0.4) mm -> sensor bias, cube not displaced.
- Failure mechanism: true g2c_x at lift: train mean -0.66 cm (sd 0.97), target -1.45 cm (sd 0.94). Grasps with true gx < -2.5 cm:
  train 1% (1/1 dropped), target 20% (4/4 dropped), finger gap ~2 cm instead of 4 cm (edge pinch). Cube slides out later.
- Noise: command jitter while lifted identical train vs target (arm step change 0.76 vs 0.73, a7 sign flips 0.37 vs 0.37).
  Forward passes: noise gives zero mean action shift (<0.003), rms 0.04-0.25 vs natural dither 0.6-1.3. Bias gives systematic shift.
- Causal sweep (5490 near-cube train obs): x-reading shift -20..+20 mm -> commanded eef dx +0.1..+9.9 mm/step (monotonic);
  +10 mm also slows descent (3.5->2.4 mm/step) and halves closing (a7 0.19->0.09). cube_pos-x column ~70%, g2c-x column ~30%.
- No normalised input is clipped (clip 10), so first layer is exactly linear in the reading.
## Candidate edit A (not saved yet)
- b0 <- b0 - 0.010*(W0[:,0]/sd0 + W0[:,7]/sd7): exact cancellation of the x bias at the input pathway.
"""
os.makedirs('/work', exist_ok=True)
with open('/work/notes.md', 'w') as f: f.write(notes)
print('\nnotes written; edited tensors so far:', edited())
```