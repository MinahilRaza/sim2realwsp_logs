HYPOTHESIS: robot0's joint controller is underdamped in the target (ζ≈0.6 vs ≈1.1, kp unchanged; robot1 unchanged); the policy's learned velocity damping is too weak for this arm, so robot0 moves ~1.8× faster, overshoots, knocks/tilts the pot before grasping and cannot hold its handle.

The matched-episode comparison supports the mechanism in every target episode: robot0's peak joint speed is 0.29–0.38 rad/s vs 0.16–0.22 in training, and the pot is tilted 5–27° (vs ≤2°) and shifted up to 7.5 cm before any grasp, i.e. robot0's gripper hits the pot; the failures are the episodes with the largest pre-grasp tilt (8, 9, 10) or the largest overshoot of robot0 past its handle (0, 5, 19), and they are spread over pot yaws from 130° to 174°, not a special subset. The damping edit changes robot0's actions mostly in the approach/lift phases (mean |Δa|≈0.10–0.12) and little while holding (0.04–0.05), as intended. Two target episodes (8, 18) reached success and later failed, so I now look at the late failure mechanism (pot drop during holding: robot0 velocities, grasp flags, tilt) to make sure the fix also covers it rather than only the approach phase.

```python
for i in [18, 8]:
    print(f"=== target ep {i}: late phase"); 
    o=tg['obs'][i]; ph=tg['phases'][i]; a=tg['actions'][i]
    d0=np.linalg.norm(o[:,13:16],axis=1); d1=np.linalg.norm(o[:,16:19],axis=1)
    for t in list(range(40,140,10))+list(range(140,500,40)):
        print(f" {t:3d} d0 {d0[t]:.3f} d1 {d1[t]:.3f} g0 {int(ph[t,2])} g1 {int(ph[t,3])} L {int(ph[t,4])} S {int(ph[t,5])} potz {o[t,2]:.3f} tilt {tilt_deg(o[t,3:7]):5.1f} |v0| {np.abs(o[t,40:47]).max():.2f} |v1| {np.abs(o[t,90:97]).max():.2f} grip0 {a[t,7]:+.2f} grip1 {a[t,15]:+.2f} eef0z {o[t,56]:.3f} eef1z {o[t,106]:.3f}")
    # where does success end
    s = np.where(ph[:,5])[0]; print(" success steps:", s.min() if len(s) else None, "->", s.max() if len(s) else None, " count", len(s))
```