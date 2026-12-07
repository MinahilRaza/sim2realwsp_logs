HYPOTHESIS: The target gripper's command integrator runs at about 0.06 per step instead of 0.2 (3.3x slower); adding gripper read-out weight on a close vote of approach-progress units (α ≈ 0.75) and on carry-progress units 2 and 76 (β ≈ 1.75–2.0) restores the training timing of grip and release in the target environment.

With β = 1.75 the predicted release on training trajectories under the target gripper lands exactly on the training release distribution (carton at x 0.038 ± 0.040, y 0.098 ± 0.110, versus 0.038 ± 0.038, 0.098 ± 0.096 in training; median delay 0), compared with x −0.051, y 0.208 for the original weights (75% of releases past x = −0.03). On the ten real target carries the predicted release is in the training-like region for 10 of 10 with β = 1.75 or 2.0, versus 3 of 10 for the original weights, and both recorded release failures move from x ≈ −0.15 back to x ≈ 0.0–0.03. Before saving anything I want the comparison with fundamentally different fixes, using the same offline metrics: (A) a plain gripper bias in either direction, (B) recalibrating the gripper velocity input by 3.33, and (C) slowing the arm by scaling the arm output rows by 0.3. For each I will report the grasp metric on real target approaches, the release delay on training trajectories with the target gripper, and for C the share of arm commands that would stay saturated and the share of episodes that would run out of time.

```python
def input_rescale_edit(k=3.33):
    Wd = {n: load_original(n).copy() for n in NAMES}
    sdv = np.sqrt(NORM['obs_var'] + NORM['epsilon']); mu = NORM['obs_mean']
    for c in [62, 63]:
        Wd['b0'] += Wd['W0'][:, c] * (k - 1) * mu[c] / sdv[c]
        Wd['W0'][:, c] *= k
    return Wd
def arm_scale_edit(k=0.3):
    Wd = {n: load_original(n).copy() for n in NAMES}
    Wd['W2'][:7] *= k; Wd['b2'][:7] *= k
    return Wd

CAND = {
    'orig': W,
    'A1 bias +0.8': bias_edit(0.8),
    'A2 bias -2.0': bias_edit(-2.0),
    'B  qvel input x3.33': input_rescale_edit(3.33),
    'D  votes a=0.75 b=1.75': vote_edit2(alpha=0.75, beta=1.75),
    'D  votes a=0.75 b=2.0': vote_edit2(alpha=0.75, beta=2.0),
}
print('GRASP on real target approaches (finger replay with target gripper model):')
for nm, Wd in CAND.items():
    summ_tg(target_grasp_eval(Wd), nm)
print('\nRELEASE and GRIP timing on training trajectories with the TARGET gripper model:')
for nm, Wd in CAND.items():
    d = eval_train_replay(Wd, GM_T); summarize_rel(d, nm)
print('\nSame on training trajectories with the TRAINING gripper model (what the edit does in the training environment):')
for nm, Wd in CAND.items():
    d = eval_train_replay(Wd, GM_R); summarize_rel(d, nm)

# C: arm slow-down by scaling arm output rows
zarm = Z_tr[:, :, :7]
act_mask = np.zeros(Z_tr.shape[:2], bool)
for e in range(100):
    if tr['success'][e]: act_mask[e, :tr['phase_first_step'][e, 5]] = True
za = np.abs(zarm[act_mask])
print('\nC arm slow-down (scale arm rows by 0.3): share of arm command components (before task completion) with |pre-clip| > 1: %.2f, > 3.33 (still saturated after scaling): %.2f' % ((za > 1).mean(), (za > 3.33).mean()))
print('  per joint share |pre|>3.33:', (za > 3.33).mean(0).round(2), ' share |pre| in (1, 3.33) (direction distorted):', ((za > 1) & (za <= 3.33)).mean(0).round(2))
bo = tr['phase_first_step'][tr['success'], 5]
print('  time budget: training success steps (back_off first): median %d, 90th pct %d; share with 3.33 x step > 500: %.2f' % (np.median(bo), np.percentile(bo, 90), (bo * 3.33 > 500).mean()))
# B: how much does the input rescale change arm actions on recorded target observations?
zB = policy_forward(CAND['B  qvel input x3.33'], O_tg.reshape(-1, 64))[5].reshape(20, 500, 8)
mov = np.abs(O_tg[:, :, 62]) > 0.005
print('B input rescale: mean |change of clipped arm action| on target steps where fingers move: %.3f ; on all steps: %.3f' % (np.abs(np.clip(zB, -1, 1) - np.clip(Z_tg, -1, 1))[mov][:, :7].mean(), np.abs(np.clip(zB, -1, 1) - np.clip(Z_tg, -1, 1))[:, :, :7].mean()))
```