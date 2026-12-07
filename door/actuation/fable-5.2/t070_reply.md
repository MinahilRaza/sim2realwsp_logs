HYPOTHESIS: The target environment delays every action by 2 control steps and uses a weaker joint tracking gain (kp about 30 instead of 50); the force-limited handle turn then lags the arm's posture, and the policy, which leans joint 1 toward a posture-dependent target angle, stops pushing at q1 of 0.85-0.9, before the handle reaches the 1.2 rad that releases the latch.

The measured quantities behind the row 1 factor are now reproducible. The failing placements are on average 0.167 rad of handle behind training at q1 = 0.7 (range 0.10-0.25), the handle gains 0.96 rad per radian of q1 at near-full push, and the ramp falls at 3.85 per radian. Recovering the deficit therefore needs the push to stay saturated for about 0.17 rad more: a factor of 2.5 gives 0.156 rad and 3 gives 0.173. The two-state model, which also counts the partial push after saturation ends, differs by only 0.013 rad between the two. So 2.5 keeps most of the benefit with the better stability margin, and I am keeping it.

The remaining unknown is the other failure mode: episodes 9 and 11 fail in both environments, and 6 of the 100 training rollouts fail. If those are approach or grip failures, I need to check that a faster joint 1 in the near approach does not make them more likely. I will look at what happens in those episodes: closest distance to the handle, maximum handle angle, joint 1's position and command over time, and the gripper state. If they fail by never engaging the handle, I will compare their near-approach states with the successes' to see whether joint 1's descent speed plays any role.

```python
def summarize_ep(D, e, name):
    o = D['obs'][e]; a = np.clip(D['actions'][e], -1, 1)
    d_ = np.linalg.norm(o[:, 10:13], axis=1)
    tmin = int(np.argmin(d_))
    print(f"  {name} ep {e:2d}: proxy {o[0, 3] - o[0, 0]:.4f} success {bool(D['success'][e])} return {D['episode_return'][e]:.0f} | min dist {d_.min():.3f} at t={tmin} | max handle {o[:, 13].max():.3f} (t={int(np.argmax(o[:, 13]))}) | final handle {o[-1, 13]:.3f} hinge {o[-1, 6]:.3f} q1 {o[-1, 15]:.3f} dist {d_[-1]:.3f} | fingers end {o[-1, 60]:.3f}/{o[-1, 61]:.3f}")

tr_fail = [i for i in range(100) if not tr['success'][i]]
print("training failures:", tr_fail)
for e in tr_fail: summarize_ep(tr, e, "TRAIN")
print("target, the two failures shared with training:")
for e in (9, 11): summarize_ep(tg, e, "TARGET")

for D, e, name in ((tr, 9, "TRAIN"), (tg, 9, "TARGET"), (tr, 11, "TRAIN"), (tg, 11, "TARGET")):
    o = D['obs'][e]; a = np.clip(D['actions'][e], -1, 1); d_ = np.linalg.norm(o[:, 10:13], axis=1)
    print(f"\n{name} ep {e}: t, dist, handle_to_eef (x,y,z), handle, hinge, q1, executed a0 a1 a2 a3 a5, a7, fingers")
    for t in [20, 40, 60, 80, 100, 120, 140, 160, 200, 240, 300, 400, 499]:
        print(f"  t{t:3d} d {d_[t]:.3f} h2e {np.round(o[t, 10:13], 3)} hd {o[t, 13]:.3f} hg {o[t, 6]:.3f} q1 {o[t, 15]:.3f} a {np.round(a[t, [0, 1, 2, 3, 5]], 2)} a7 {a[t, 7]:+.2f} f {o[t, 60]:.3f}/{o[t, 61]:.3f}")
```