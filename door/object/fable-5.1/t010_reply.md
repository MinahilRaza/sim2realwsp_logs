HYPOTHESIS: the target handle assembly differs physically (gripper not blocked by it on approach; fingers can close much further while "holding"; eef sits 2 cm lower and 3.5 cm further out than in training), so the learned grasp/contact geometry is wrong and the gripper slides off the lever while turning and pulling.

While "holding" (handle 0.3-1.4 rad), training keeps a finger gap of 0.023-0.040 (median 0.033) with the eef centred on the handle site (offset ≈ (0, -0.011, +0.003)), whereas the target shows a gap median of 0.018 (5th percentile 0.0015 = fully closed on nothing) with the eef 3.5 cm further toward the robot and 2.2 cm below the site. I will now look at a matched pair with identical approach (ep2) through the turning phase, including eef orientation and the gripper command a7, to understand how the gripper rides on the handle in each environment and at what point the target grasp slips.

```python
e=2
print("t | TRAIN hq hinge h2e(xyz) grip a7 quat | TARGET hq hinge h2e grip a7 quat")
for t in range(40,240,10):
    a=o_tr[e,t]; b=o_tg[e,t]
    print(t, f"| {a[13]:.2f} {a[6]:.2f}", a[10:13].round(3), f"{a[60]:.3f} {a_tr[e,t,7]:+.2f}", a[52:56].round(2), f"| {b[13]:.2f} {b[6]:.2f}", b[10:13].round(3), f"{b[60]:.3f} {a_tg[e,t,7]:+.2f}", b[52:56].round(2))
print("mean a7 steps 40-150 train/target:", a_tr[:, 40:150, 7].mean().round(3), a_tg[:, 40:150, 7].mean().round(3))
```