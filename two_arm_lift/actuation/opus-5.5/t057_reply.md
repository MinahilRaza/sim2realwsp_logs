HYPOTHESIS: Robot0's joint damping in the target environment is about half the training value, so robot0 moves too fast and overshoots, disturbing the pot during reach, grasp and hold.

The eigenvalue check shows that A adds no instability. In the target plant it lowers the 95th-percentile spectral radius (1.29 to 1.21 at kd 7.07, 1.33 to 1.25 at kd 5.66). On the training plant it is essentially neutral (0.49 versus 0.55 of states slightly above 1, p95 1.16 versus 1.17). Even the original policy sits near 1 because of the joint-position integrator, so the eigenvalues mainly confirm that nothing breaks. For the final comparison I want one table of the fundamentally different candidates in both environments, scored the same way: one-step velocity mismatch, 8-step closed-loop mismatch on the target (kd 7.07) and training (kd 14.14) plants, and action changes. The candidates are:
- the original policy;
- gain-only rescaling of robot0's arm rows (C, s = 0.87 and 0.5);
- input-reading rescaling (B, the robot0 joint-velocity input columns × 1.5);
- A, and A with s=1.

If A stays best in the target plant with a moderate cost in training, it is the submission.

```python
cmp = {'orig': W, 'C s0.87 (gain)': build_C(0.87), 'C s0.50 (gain)': build_C(0.5),
       'B vel-in x1.5': build_B(1.5), 'A s.87 K2': A_, 'A s1 K2': A1}
for nm, Wx in cmp.items():
    eval_cand(Wx, nm)
```