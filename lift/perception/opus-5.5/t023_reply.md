HYPOTHESIS: The target's only change is a corrupted cube-position observation: a constant bias of (+0.0100, 0, 0) m plus white noise (σ ≈ 3 mm). The bias shifts grasps toward the cube's −x edge, and those edge grasps fail. Fix A (exact input-level bias removal in b0) repairs the cause.

The premature-closing check rules out noise as a separate failure route. Before the gripper arrives at the cube, the gripper command is positive on only 2.4% of steps in the recorded target. That figure is 3.5% for Fix A on target states and 3.9% for Fix A on synthetic noisy training states, compared with 8.0% in clean training. In every case the fingers are fully open at arrival (median 0.038). The target's grasp-offset spread is also no wider than training's (10–90% width 0.0225 vs 0.0257). Noise therefore adds jitter but does not cause failures, and a noise-attenuation edit would trade away real signal: the noise enters through exactly the same input coefficients as the true cube position. I am keeping Fix A without further changes. Here I'll verify that the submitted weights are exactly Fix A (only b0 edited, matching the analytic formula), back them up, and write the final notes. If only b0 differs and it matches the formula to float precision, the submission is reproducible.

```python
cw = current_weights()
print('edited tensors:', edited())
for n in NAMES:
    d = np.abs(np.asarray(cw[n]) - np.asarray(W_orig[n])).max()
    print(n, 'max change vs original', float(d))
print('b0 matches Fix A formula:', np.abs(cw['b0'] - bias_corrected_b0(W_orig)).max())
print('b0 change stats: mean |db0| %.4f max %.4f' % (np.abs(cw['b0']-W_orig['b0']).mean(), np.abs(cw['b0']-W_orig['b0']).max()))
if os.path.exists('/work/best_A'): shutil.rmtree('/work/best_A')
shutil.copytree('/work/edited','/work/best_A')
with open('/work/notes.md','a') as f:
    f.write("""
## Further findings
- Other obs channels uncorrupted (cos/sin, vel fd, quat, gripper all match train behaviour).
- Train: first-lift grasp offset < -2cm -> 57% success (n=7), else 91-96%. Target offsets shifted (median -0.0136 vs -0.0072), 5/20 in fragile bin -> explains failures.
- Pathway dose-response (grasp-phase cmd eef dx residual, mm/step; none 2.91): g2c-only 2.04, cube-only 0.84, both 0.5x 1.45, both 1x -0.06, 1.5x -1.62.
- Sparse unit fixes inadequate (top40 units = 38% of effect; residual 0.99). Effect distributed.
- Alternatives (residual dx approach/grasp/lift mm; |da|): A input b0 -0.03/-0.06/-0.06, 0.001 | B b1 linearised -0.31/-0.13/-0.28, 0.007-0.009 | C b2 linearised -0.32/-0.23/-1.20, 0.018-0.033. A best.
- Noise not a failure cause: a7>0 before arrival 2.4-3.9% (target/FixA) vs 8% clean train; fingers open at arrival; offset spread not wider. Noise enters with same coefficients as signal -> no free denoising per frame; no noise edit.
- Train-env effect of A: mirrored shift; predicted fraction of |offset|>2cm grasps 7% -> ~1% (linear-shift assumption), so train score should stay ~85-92%.
## CURRENT BEST = Fix A (only b0), saved in /work/edited and /work/best_A. Computed run 14, saved run 15. Expected target success ~85-91% (vs 80% recorded 16/20).
""")
print(open('/work/notes.md').read()[-600:])
```