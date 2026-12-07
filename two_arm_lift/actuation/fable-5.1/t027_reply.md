HYPOTHESIS: robot0's joint controller is underdamped in the target (ζ≈0.6 vs ≈1.1, kp unchanged; robot1 unchanged); due to per-step target re-anchoring the arm responds ~1.7–1.8× more strongly per unit command and carries momentum, so robot0 overshoots and knocks/tilts the pot.

Because the ±1 clip removes ~40% of the nominal velocity feedback in fast states, a nominal c=3 yields realized damping ≈1.7 per rad/s at high speed (the model's ideal 1.9–2.5) and the full 3 at low speed (model ideal 1.3–1.9; this over-damps slightly but all per-step eigenvalues stay |λ|≤0.11 in the target and ≤0.19 in training, i.e. no oscillation), while the maximum added term is ≈1.1 action units at the velocity clip. Holding-phase velocities (~0.02–0.03 rad/s) make the term ≈0.1 there, so the sustained holding commands are preserved. I now save c=3.0 (α=1.5), verify reproduction, re-measure the per-phase action changes and slopes, keep the c=2 version in /work/best_1 and the new one in /work/best_2, and update the notes.

```python
c_final = np.full(7, 3.0); alpha_final = 1.5
WF = build_damping(c_final, alpha=alpha_final)
for k in NAMES: save_edit(k, WF[k])
Wcur = current_weights(); print("saved == built:", all(np.array_equal(Wcur[k], WF[k]) for k in NAMES))
if os.path.exists('/work/best_2'): shutil.rmtree('/work/best_2')
shutil.copytree('/work/edited', '/work/best_2')
SF = diag_slopes(WF, Xs); print("edited diag slopes /(rad/s):", (np.diag(SF[:7])/np.sqrt(NORM['obs_var'][40:47])).round(2))
print("off-diagonal robot0 slopes unchanged? max |S_edit - S_orig| off-diag:", np.abs((SF[:7]-diag_slopes(W,Xs)[:7])*(1-np.eye(7))).max().round(3), " robot1 rows max change:", np.abs(SF[8:]-diag_slopes(W,Xs)[8:]).max().round(3))
for name,d in [('train',tr),('target',tg)]:
    O = d['obs'].reshape(-1,119); X = normalize(O); P = np.concatenate([phase_of(d['phases'][i]) for i in range(d['obs'].shape[0])])
    da = actions_from(Wcur,X)-actions_from(W,X)
    for p,pn_ in enumerate(['approach','grasping','lifting','holding']):
        sel=P==p; print(f"{name} {pn_:9s} mean|da| robot0 joints {np.abs(da[sel,:7]).mean():.3f} (max {np.abs(da[sel,:7]).max():.2f}) grip0 {np.abs(da[sel,7]).mean():.3f} robot1 {np.abs(da[sel,8:16]).mean():.3f}")
with open('/work/notes.md','a') as f:
    f.write("""
## Update (run 26-27): saturation analysis and final gain
- Holding the pot needs sustained robot0 commands 0.5-0.8 on joints 2,3,5 (position offset vs load) -> global W2 row scaling rejected (pot would sag).
- Clip removes ~40% of nominal damping in fast approach states (realized/nominal ~0.57). Model ideal: 1.3-1.9 small-v, ~2.5 to match saturated speed.
- FINAL (SAVED, /work/best_2): c=3.0 nominal, alpha=1.5 -> slopes ~[-6.5,-3,-4.6,-7,-6.5,-5,-4.3]; realized ~1.7/rad/s at high speed.
  Per-step eigenvalues |lambda|<=0.11 target, <=0.19 train. /work/best_1 = c=2.0 version.
""")
print("done")
```