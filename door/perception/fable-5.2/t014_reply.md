HYPOTHESIS: The target environment's handle_pos sensor reads +1.0 cm too far along world x (constant in every episode and at every step) and adds white Gaussian noise of 3 mm std per axis; both errors pass unchanged into handle_to_eef_pos, shifting the first-layer pre-activations by a fixed vector, so the policy positions the gripper about 1 cm off and is blocked short of the handle in about a third of episodes.

Run 13 passes all three offline checks for the first-layer correction. With the sensor bias added synthetically to all 100 training episodes, the edited policy reproduces the original clean actions to 8e-8; with noise added as well the error is 0.025 with no mean offset, against 0.075 for the unedited policy, and it is uniform across the 100 initial states (0.021 to 0.034 per episode). On the target approach steps the edit commands a gripper shift with a negative x component on 99 to 100 percent of steps, as predicted, though it is not a pure x move: it also has a downward component about 0.5 to 0.8 times as large, which I take to be the policy's own learned response to the corrected reading. On the target data the residual is 0.02 to 0.05 in every episode and every task phase with mean error near zero, where the original shows a consistent offset of up to 0.26 on joint 4 and -0.18 on the gripper. The measured bias is 0.00995 m with standard error 0.00003 m; I will use 0.0100 m, since the 0.05 mm difference is irrelevant. I will first confirm the error is a pure offset and not a scale error, then save the b0 edit, reload it to verify that only b0 changed, and keep a copy.

```python
import shutil, os
# pure offset vs scale error: regress x-error on true handle position and on eef position (model of the data)
tx = pred_tg.reshape(-1, 3); ex = res.reshape(-1, 3)[:, 0]
A_ = np.concatenate([tx - tx.mean(0), np.ones((tx.shape[0], 1))], 1); coef, *_ = np.linalg.lstsq(A_, ex, rcond=None)
print('x-error regressed on true handle (x,y,z) [slopes, intercept]:', coef.round(5), ' handle x range (m):', tx[:, 0].min().round(3), tx[:, 0].max().round(3))
print('  slope SE approx:', (0.003 / (np.sqrt(len(ex)) * tx.std(0))).round(5))

# ---- save Fix A: first-layer bias correction for the +1 cm world-x offset on handle_pos x (obs 3) and handle_to_eef_pos x (obs 10)
W0o = load_original('W0').astype(np.float64); b0o = load_original('b0').astype(np.float64)
sd_ = np.sqrt(NORM['obs_var'].astype(np.float64) + float(NORM['epsilon']))
BIAS_X = 0.01
shift = W0o[:, 3] * (BIAS_X / sd_[3]) + W0o[:, 10] * (BIAS_X / sd_[10])
b0_new = (b0o - shift).astype(np.float32)
save_edit('b0', b0_new)
print('edited tensors:', edited())
Wcur = current_weights()
for n in NAMES:
    if n in Wcur: print(n, Wcur[n].shape, Wcur[n].dtype, 'max abs change vs original', float(np.abs(Wcur[n].astype(np.float64) - load_original(n).astype(np.float64)).max()))
a_chk = policy_act(Wcur, Otg)
print('saved policy on recorded target obs vs original on bias-removed obs: max abs diff', np.abs(a_chk - a_nb).max(), ' rms vs intended', np.sqrt(((a_chk - a_int) ** 2).mean()))
os.makedirs('/work/best_1', exist_ok=True)
for f in os.listdir('/work/edited'): shutil.copy(os.path.join('/work/edited', f), '/work/best_1/')
print('copied', os.listdir('/work/best_1'))
with open('/work/notes.md', 'a') as fh:
    fh.write(r"""
## Alternatives compared (run 12): rms vs intended action on target obs | rms change on train obs
- orig 0.0974 | 0 ; A (b0 -= dpre) 0.0328 | 0.0754 ; B1 (b1 mean compensation) 0.0371 | 0.0737 ; B2 (b2 mean compensation) 0.0523 | 0.0846 ;
  C (read handle x from door sensors) 0.3678 | 0.2354 (door sensors carry no yaw/hinge/handle-angle info -> rejected).
## Offline checks of A (run 13)
- Train obs + synthetic bias: edited == original clean action (8e-8). + noise: rms 0.025 (orig 0.075), mean error ~0, per-episode 0.021-0.034 over 100 initial states.
- Target: residual 0.02-0.05 per episode, uniform across phases, mean ~0. Commanded gripper shift on approach has x<0 on 99-100% of steps (also a -z component).
- Bias estimate 0.00995 +- 0.00003 m; used 0.0100.
## SAVED (run 14): b0 <- b0 - (W0[:,3]*0.01/sd[3] + W0[:,10]*0.01/sd[10]); copy in /work/best_1. Noise left untreated (benign, no exact linear denoiser).
""")
```