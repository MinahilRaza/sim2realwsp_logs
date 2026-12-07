HYPOTHESIS: the cube is about three times heavier in the target environment; it is clamped off-centre between asymmetric fingers (a configuration absent from training), and the policy's extrapolated responses to both the off-centre cube reading and the asymmetric finger readings press the hand down instead of lifting (stall and jams); the weight also loads the arm in every hold, and tipped cubes freeze the policy on an out-of-range tilt reading.

The static field around the frozen poses is not conclusive. For target episode 15 the edited policy opens the gripper at once (a7 -0.66) and, with the gripper open, commands a fast move toward the cube and downward, which looks like a normal re-approach. For the two training cases the gripper command sits near zero at the sideways point the hand is drawn to, and the field shows the gripper closing again well above the cube. But I had to set the joint velocities to zero for these synthetic states, and run 70 showed that "hand stopped" is itself what triggers closing, so the closing seen here is partly an artefact of the test. My honest conclusion is that the tilt edit certainly un-freezes the policy and makes it treat the cube as the ordinary cube it is, but recovery after un-freezing is plausible rather than demonstrated.

I also re-examined the idea of correcting the 5.5 mm sideways bias at descent and am now confident it should be left alone: descents with 4–12 mm of offset never knock the cube (0 of 36), while well-centred ones do so 14% of the time.

One last check before finishing concerns the grasp-formation window in the clean target episodes, where an input edit to the finger readings could in principle disturb grasps that work. I will list, per target episode, the action changes and gripper sign flips between steps 84 and 110 and the finger asymmetry there.

```python
print('grasp-formation window t=84..110, per target episode: mean |d arm a| (max), a7 sign flips, finger midpoint range, drive original -> edited, outcome')
aB = policy_act(W, Go.reshape(-1, 60)).reshape(20, 500, 8); aN = policy_act(Wfinal, Go.reshape(-1, 60)).reshape(20, 500, 8)
for i in range(20):
    sl = slice(84, 111)
    dA = np.abs(aN[i, sl, :7] - aB[i, sl, :7])
    fl = np.sign(aN[i, sl, 7]) != np.sign(aB[i, sl, 7])
    v0 = drive_and_grip(W, Go[i, sl])[0]; v1 = drive_and_grip(Wfinal, Go[i, sl])[0]
    md = mid(Go[i, sl]) * 1000
    tfirst = first_true(Gs[i] > 0)
    print(f'  ep{i:2d}: |d arm a| {dA.mean():.3f} (max {dA.max():.2f}) | a7 flips {fl.sum():2d}/27 (a7>0: {np.mean(aB[i, sl, 7]>0):.2f} -> {np.mean(aN[i, sl, 7]>0):.2f}) | midpoint {md.min():+5.1f}..{md.max():+5.1f} mm | drive {v0.mean():+.3f} -> {v1.mean():+.3f} | first lift t={tfirst} | {"success" if tg["success"][i] else "FAIL"}')

# same for the 100 training episodes, summarised
aBt = policy_act(W, To.reshape(-1, 60)).reshape(100, 500, 8); aNt = policy_act(Wfinal, To.reshape(-1, 60)).reshape(100, 500, 8)
dAt = np.abs(aNt[:, 84:111, :7] - aBt[:, 84:111, :7]).mean((1, 2)); flt = (np.sign(aNt[:, 84:111, 7]) != np.sign(aBt[:, 84:111, 7])).sum(1)
clean = np.array([first_true(Ts[i] > 0) for i in range(100)]); clean_m = (clean > 0) & (clean < 115)
print('\ntraining episodes, same window: mean |d arm a| median %.3f, 90th pct %.3f, max %.3f (episode %d) | a7 flips per episode: median %d, 90th pct %d, max %d' % (np.median(dAt), np.percentile(dAt, 90), dAt.max(), int(np.argmax(dAt)), np.median(flt), np.percentile(flt, 90), flt.max()))
print('   clean first lifts (lifted before t=115, n=%d): mean |d arm a| median %.3f, max %.3f; a7 flips max %d' % (clean_m.sum(), np.median(dAt[clean_m]), dAt[clean_m].max(), flt[clean_m].max()))
print('   others (n=%d): episodes and |d arm a|:' % (~clean_m).sum(), [(int(i), round(float(dAt[i]), 3)) for i in np.where(~clean_m)[0]])
```