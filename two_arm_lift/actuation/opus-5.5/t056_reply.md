HYPOTHESIS: Robot0's joint damping in the target environment is about half the training value, so robot0 moves too fast and overshoots, disturbing the pot during reach, grasp and hold.

The recorded finger widths show that the gripper responds in proportion to the command magnitude, not its sign. With a command in [-0.1, 0) the fingers move +0.0003 per step, with [-1, -0.5) +0.0048. My remembered sign-based gripper model is therefore wrong for this data, and I drop it. A's gripper sign flips all occur at original |a| ≈ 0.03 (at most 0.17), with mean biases below 0.008 and no systematic opening while grasped, so this leak is negligible.

One more robustness property remains: A must not destabilise robot0's 20 Hz closed loop in any recorded state. That includes the training plant, where the extra damping is surplus, and weaker damping than estimated. I will compare the largest eigenvalue of the linearised one-step closed loop for the original and A, over all free-motion states, at kd = 5.66, 7.07, 8.5 and 14.14. If A has no state above 1 wherever the original is stable, and lowers the eigenvalues in the target plant, the edit is safe. Then I will update the notes.

```python
def rho_stats(Jx, kd_):
    M = closed_loop_M(*Jx, kd=kd_)
    r = np.abs(np.linalg.eigvals(M)).max(1)
    return np.median(r), np.quantile(r, 0.95), (r > 1.0).mean()
for lab_, OB in [('target', OBS_free_tg), ('train', OBS_free_tr)]:
    JA = jac_robot0(A_, OB)[:3]
    for kd_ in (5.66, 7.07, 8.5, 14.14):
        ro = rho_stats(JC[(lab_, 'orig')], kd_); ra = rho_stats(JA, kd_)
        print('%-6s kd %.2f | orig rho med %.3f p95 %.3f frac>1 %.3f | A rho med %.3f p95 %.3f frac>1 %.3f' % (lab_, kd_, *ro, *ra))

notes_add = '''
## Session 2 (runs 41-55)
- A residual vs intended clip(s*pre-Kv): mean |pre res| 0.03-0.07/joint, bias <0.016 (run 41). Units of A are already the cheapest to freeze (run 42).
- Near handle pre-grasp (target): damping lost to clip on 4-23% joint-steps (<5cm), 6-34% (5-12cm) (run 43).
- Target failure modes (run 44): robot0 never grasps (seeds 0,5,15,19); robot0 grasps early and lifts or tilts alone, robot1 never grasps (7,8,9,10,14); drop after success (18).
- Metric floor (run 51, qv8 at kd7.07 target): V2 ideal outside net 0.087, V1 best in-net 0.482, A 0.491, freeze-only 0.755 (kd14: 0.126), orig 0.738. => the floor is the output clip, not the freeze.
- Saturated |pre| median ~1.45 (q90 2.0-3.0) (run 52). Lower s with matched K is worse (s0.75/K1.4 0.501, s0.65/K0.85 0.564). s=1 variants (static torque preserved): s1/K2 0.528, s1/K2.83 0.566 (run 53). Plant coefficients: s 0.85-0.90, K 1.93-2.22.
- K strength (run 49, target qv8 at kd 5.66/7.07/8.5/10.6/14.14): orig 1.017/0.738/0.513/0.268/0; A K2 0.629/0.491/0.402/0.361/0.401; K1.5 0.651/0.494/0.386/0.322/0.369; K2.5 0.624/0.525/0.464/0.408/0.437.
- Braking check (run 54): target fast (|v|>0.15) near-handle joint-steps n=2223: mean command change along v -0.31 (unclipped -0.43); slow states 0.09. A s=1: -0.24.
- Gripper response is graded with command magnitude (not its sign) (run 55); A's gripper sign flips occur at |a|~0.03; harmless.
- Current best: A = build_A() defaults (s=0.87, K=2.0), saved, = /work/best_1.
'''
with open('/work/notes.md', 'a') as f: f.write(notes_add)
print('notes updated')
```