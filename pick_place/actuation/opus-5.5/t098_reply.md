HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo about half as stiff. The arm therefore moves at ~0.5–0.7× the training speed. The policy then (1) closes the gripper too early and too high because it reads its low joint_vel as "arriving", and (2) releases the carton with the hand lagging in x, so it lands nearer the compartment's +x edge.

best_1 changes the arm commands by ~0.09–0.10 on a mean magnitude of ~0.8 in every active phase (approach, grasp, lift/carry), and much less after placement (0.04–0.07). Gripper sign flips concentrate in the approach (14.5% target, 11% train) and are rare elsewhere (~4%). The arm changes during carry deserve a closer look. If the rescaled joint_vel acts as stronger damping and slows the already-slow carry, it could worsen the x lag at release, failure mode (2). I already built a carry_probe in an earlier session. I'll inspect its interface and, if it fits, compare carry duration and release/landing positions for orig vs best_1 on the target plant. A later, more −x release with best_1 would confirm the edit is benign or helpful in carry; a slower path with more +x releases would refute it.

```python
for f in ['carry_probe', 'carry_eval']:
    try: print('-----', f, '\n', inspect.getsource(globals()[f])[:1400])
    except Exception as ex: print(f, ex)
```