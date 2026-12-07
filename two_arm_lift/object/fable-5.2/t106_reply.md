HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m, handles 2.8 cm higher and 1.4 cm further out), so the policy's fixed-timing shoulder descent lands the open gripper on the rim/bar top before it is horizontally aligned (stall), and its absolute hold height leaves the taller pot's bottom too close to the 10 cm threshold; a residual weak bin (robot1, yaw ≥ 40°) comes from the wider body under its outer finger.

The sensitivity sweep on a second fresh set shows the rule-based strengths sit in the middle of their plateaus. For robot0 the target clean share is 0.74 at 2.58, 0.80 at 2.81, 0.845 at 3.03 and 0.815 at 3.26, then falls to 0.645 at 3.50 because 7.5% of grippers never come down; so the usable band is roughly 2.8-3.3 and too much delay is the more dangerous side. For robot1 the target share is flat from 1.41 to 3.0 (0.71-0.79) with no deadlocks, but training drops above 2.3 (0.917 at 2.26, 0.708 at 3.0), so 1.97 is the safe middle; 1.41 is slightly worse on target (0.708 vs 0.745). Together with the 600-start comparison this settles it: I am switching the submission from `best_2` to the single-rule candidate (3.03 / 1.97). I will rebuild it from its components (B via `build_B`, then the direction edit with the calibrated strengths), confirm it equals the stored `best_1`, save all four changed tensors in this run, and verify that the saved weights reproduce its actions. I will keep a copy as `/work/best_3`.

```python
import numpy as np, shutil, os
# rebuild the final candidate from its components
W_B_fin, S_fin = build_B(W_orig)                                   # component B: size-proportional vertical re-reading (W0 cols 2, 9, 12 and b0)
G_SUBMIT = {0: float(gamB[0]), 1: float(gamB[1])}                  # component A strengths: median early shoulder drive under B, mean of train and target medians
W_SUBMIT = edit_shoulder_dir(W_B_fin, d_B, mref_B, G_SUBMIT)       # component A: shoulder rows 1 and 9 of W2, b2[1], b2[9]
print('strengths', G_SUBMIT)
for n_ in ['W0', 'b0', 'W1', 'b1', 'W2', 'b2']:
    print(f'  {n_}: vs stored best_1 max|diff| {np.abs(W_SUBMIT[n_] - W_final1[n_]).max():.2e} | vs original max|diff| {np.abs(W_SUBMIT[n_] - W_orig[n_]).max():.4f} | changed entries {(np.abs(W_SUBMIT[n_] - W_orig[n_]) > 1e-12).sum()} of {W_orig[n_].size}')
# not a pure rescaling of a whole tensor
for n_ in ['W0', 'b0', 'W2', 'b2']:
    ratio_ = W_SUBMIT[n_][np.abs(W_orig[n_]) > 1e-6] / W_orig[n_][np.abs(W_orig[n_]) > 1e-6]
    print(f'  {n_}: ratio new/orig min {ratio_.min():.3f} max {ratio_.max():.3f} (not a constant factor)')
for n_ in ['W0', 'b0', 'W2', 'b2']:
    save_edit(n_, W_SUBMIT[n_].astype(load_original(n_).dtype))
print('edited tensors now:', edited())
Wc_ = current_weights()
Xt_ = np.concatenate([obs_tgA.reshape(-1, 119)[::37], obs_trA.reshape(-1, 119)[::211]]).astype(np.float32)
print('saved weights vs intended candidate: max action diff', float(np.abs(policy_act(Wc_, Xt_) - policy_act(W_SUBMIT, Xt_)).max()), '| vs original (mean abs diff)', float(np.abs(policy_act(Wc_, Xt_) - policy_act(W_orig, Xt_)).mean()))
if os.path.isdir('/work/best_3'): shutil.rmtree('/work/best_3')
shutil.copytree('/work/edited', '/work/best_3')
print('best_3 files', sorted(os.listdir('/work/best_3')))
with open('/work/notes.md', 'a') as f_:
    f_.write("""
## Runs 91-106
- Size sweep (run 92), both-clean orig/best_1/best_2: 0 mm .66/.66/.65, 7 mm .41/.69/.67, 14 mm .12/.59/.65, 21 mm .01/.45/.38, 28 mm .00/.16/.06. Graceful.
- Sequencing (run 95/96): fingers fully open at touchdown (78 mm), straddle .99; close commands follow the delayed descent (state driven). r0 step-0 close cmd = 1-step blip.
- Alternatives (run 97) TARGET r0/r1/both: B only .23/.43/.09, A only .64/.66/.46, B + uniform shoulder x0.5 .27/.56/.15 (lift intent cut 25%), x0.3 .34/.67/.19 (lift cut 50-70%), A+B .86/.75/.65.
- Lift onset OK (run 98): first 5 steps after both grasps, intended dz r0 +21.6 r1 +13.1 (train +27.6/+14.4). Stuck both-grasped states = seeds 2, 21 (late r0 grasp after bar landing).
- Hold (run 99): target r1 zero crossing +0.3 cm (orig) -> +2.4 cm (edit): pot bottom ~13.9 cm (= train 13.9). Train unchanged. s in hold: train -0.07, target +0.94.
- Stall retry (run 101): from recorded stall states orig presses 98-100%; edit: r0 retreats+returns 41%, clean re-touch 34% (orig 2%); r1 no gain.
- FRESH STARTS (run 104, n=600, generator verified to 0.1 mm): TARGET orig .223/.477/.127, best_1 .830/.772/.620, best_2 .817/.727/.577; TRAIN orig .733/.893/.673, best_1 .767/.905/.682,
  best_2 .735/.918/.657; WIDE target (xy .045, yaw 75, arm x1.5) orig .133, best_1 .470, best_2 .430.  => best_1 better out of sample.
- Sensitivity (run 105, n=400 fresh): gamma0 2.58/2.81/3.03/3.26/3.50 -> target r0 .74/.80/.845/.815/.645 (deadlock 7.5% at 3.5); gamma1 1.41..3.0 -> target r1 .71-.79 flat, train r1 drops above 2.3.
- FINAL (run 106): /work/edited = /work/best_3 = best_1 = B + A with gammas 3.03 / 1.97 (rule: median early shoulder drive under B, mean of train and target). Rebuilt from components and saved in run 106.
""")
```