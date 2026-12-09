HYPOTHESIS: Two mechanisms. (1) The robot's near-goal 4–5 Hz oscillation comes from the policy's velocity read-outs having too much high-frequency loop gain for the robot's command path; edit A (velocity read-outs ×0.5, gripper velocity ×0) addresses this. (2) A smaller, environment-independent part of the hold offset arises because about 20% of the policy's error correction was delegated to body motion that never happens with the body held fixed; raising the arm's error read-out ×1.35 (candidate C) compensates.

The far-phase check shows C keeps the long-range reach essentially intact. Commanded displacements turn by a median 8° (p90 18°) and are a median 5% longer (p10–p90: 0.83–1.30) than the original's. At the first step after a goal switch they are 16% longer, at nearly the same direction (6.5°). Since the reference generator moves the arm at its 1.2 rad/s limit when far, this changes little in what the arm does. The intended effect, a stronger correction near the goal, shows as +1.15 cm. The factor 1.35 is the one at which the arm alone delivers the one-step correction that arm + body delivered originally (0.78 vs 0.787 cm per cm, averaged over axes). I will now save C: W0 = A plus the err5 columns ×1.35. I will keep A in /work/best_1 and C in /work/best_2, and record everything in the notes. Then I will verify that the saved tensor matches the intended column factors exactly and that no other tensor changed.

```python
save_edit('W0', WC['W0'].astype(load_original('W0').dtype))
Wsaved=current_weights()
ratio=lambda cols: np.unique(np.round(Wsaved['W0'][:,cols]/np.where(W_orig['W0'][:,cols]==0,1,W_orig['W0'][:,cols]),4))
other=np.setdiff1d(np.arange(240), np.r_[ARMQD6,F1X_QD,TV_COLS,ERR_COLS])
print('edited tensors', edited(), '| qd6', ratio(ARMQD6), 'tv', ratio(TV_COLS), 'err', ratio(ERR_COLS), 'f1x max', np.abs(Wsaved['W0'][:,F1X_QD]).max(), '| other cols max diff', np.abs(Wsaved['W0'][:,other]-W_orig['W0'][:,other]).max())
print('other tensors unchanged:', all(np.array_equal(Wsaved[k],W_orig[k]) for k in NAMES if k!='W0'))
os.makedirs('/work/best_2', exist_ok=True)
for f in glob.glob('/work/edited/*'): shutil.copy(f, '/work/best_2/')
with open('/work/notes.md','a') as fh:
    fh.write("""
## Checks of edit A (runs 39-42)
- Calm training hold: time-averaged commanded-tip shift 0.03 cm (hold point unchanged); per-step 0.5 cm = removed dither.
- Reactivity |theta - static intent| at robot hold states halves (ratio 0.39-0.52; wr1 0.234->0.112 rad).
- Gain-margin (max |lam| at phase 0) over 9 robot plant variants (gain x0.7/1/1.4, +0/1/2 steps): orig up to 1.58 (unstable at nominal);
  A <= 0.84 everywhere.
## Hold offset (runs 43-50)
- Residual hold error ~3.2 cm, vertical part correlates with body commands (pitch r=-0.81, height r=+0.71). act_hist body := nominal
  makes it WORSE (refuted act_hist anticipation). Goal-shift test: commanded body change would add 18-23% of the one-step correction
  (PPO had body free) -> arm under-corrects with body fixed.
- Static equilibrium model (q=theta, vel=0, fixed-point of policy+FK) validated: pred median 3.24 vs observed 3.32 cm, corr 0.83.
- err5 cols x1.35 = arm alone matches orig arm+body one-step response (0.78 vs 0.787 cm/cm).
- C = A + err5 x1.35: train eq median 3.22->2.74, p90 4.70->3.96, max 5.09->4.40, frac>4.5cm 18%->0%. Robot goal eq g1 3.07->2.57,
  g2 4.40->3.65, g3 5.37->4.44, g0 7.4->6.8 (still fail). Loop margins unchanged (worst 0.84). Approach cmd +1.15 cm toward goal;
  far phase: direction median 8 deg, length ratio median 1.05.
- SAVED C (run 52) = current best, in /work/best_2. A alone in /work/best_1.
""")
```