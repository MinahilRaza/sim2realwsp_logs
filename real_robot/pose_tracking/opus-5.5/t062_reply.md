HYPOTHESIS: Two mechanisms. (1) The robot's near-goal 4–5 Hz oscillation comes from the policy's velocity-feedback read-outs (joint velocities, fingertip velocity and the rattling gripper velocity) having too much high-frequency gain for the robot's command path. (2) About 20% of the policy's error correction was delegated to body motion that never happens with the body held fixed. Edit D addresses both with margin under both plant models: velocity read-outs ×0.3, gripper velocity ×0, error read-out ×1.35.

D's side effects are close to C's:
- The hold point is identical (static equilibria differ by 0.000 cm; time-averaged commanded tip by ≤0.02 cm).
- Far-phase command direction changes by a median 9.6° (C 8.1°), length ratio median 1.03, again mostly in the wrist roll. Fewer commands sit near joint limits (16.7% vs 27.8% originally).
- Near-goal reactivity on the robot's recorded states falls to 0.29× the original (wr1 0.234 → 0.068 rad), versus 0.48× for C.

By the criterion stated before this comparison (largest κ keeping both plant models below ~0.9 in every band over all variants), D is the choice. I will now save D's W0, verify the exact column factors, keep copies (A in best_1, C in best_2, D in best_3), and update the notes with the code-based model results and the decision.

```python
save_edit('W0', WD['W0'].astype(load_original('W0').dtype))
Wsaved=current_weights()
print('edited', edited(), '| qd6', ratio(ARMQD6), 'tv', ratio(TV_COLS), 'err', ratio(ERR_COLS), 'f1x max', np.abs(Wsaved['W0'][:,F1X_QD]).max(), '| other cols max diff', np.abs(Wsaved['W0'][:,other]-W_orig['W0'][:,other]).max(), '| other tensors unchanged', all(np.array_equal(Wsaved[k],W_orig[k]) for k in NAMES if k!='W0'))
os.makedirs('/work/best_3', exist_ok=True)
for f in glob.glob('/work/edited/*'): shutil.copy(f, '/work/best_3/')
with open('/work/notes.md','a') as fh:
    fh.write("""
## Independent plant model + final choice (runs 53-62)
- Signed horizons: joint-space qd read-out leads (+0.06..0.12 s, sh0-wr0), wr1 damped (-0.10 s); tip_vel read-out damps (-0.07..-0.13 s);
  net consistent-motion horizon ~0 (wr1 -0.22 s). Velocity info spread over ~half of layer-0 units (top-128 removal only 12.2->9.5)
  -> input-column edit is the right granularity.
- Code-based robot plant (filter, tau0.1 ref, predict 0.865 passthrough, ZOH 0.109 s, measured SDK step resp.) and code-based train plant:
  orig robot loop high 1.62-1.71 (unstable), train small-signal 2.82 (unstable, capped by accel limit -> dither). C (kv .5) robot 0.86-0.88,
  x1.4 gain -> 1.23. Criterion: largest kv with both models <0.9 over gain x0.7/1/1.4 and +0/1/2 steps:
  kv .4 -> code worst 1.11; .35 -> 0.99; .3 -> 0.86 (ARX worst 0.64).
- D = kv 0.3 + f1x qd 0 + err5 x1.35: same equilibria as C; far-phase dir change median 9.6 deg; robot hold reactivity 0.29x orig.
- SAVED D (run 62) = SUBMITTED CANDIDATE, copy /work/best_3. (A: /work/best_1, C: /work/best_2)
""")
```