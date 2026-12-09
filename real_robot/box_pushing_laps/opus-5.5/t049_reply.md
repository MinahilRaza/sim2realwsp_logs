HYPOTHESIS: The ±0.15 per-axis clip, with 2-4 times more base latency, distorts the executed base twist, most of all near the goal. Fix A (velocity outputs × 0.5 with last_action compensation) restores the intended twist at half speed and changes nothing on the arm.

Fix A changes the executed command direction by more than 10° in 37% of approach steps, 55% of push steps and 67% of near-goal steps. Its speed is about 0.9× the current one (saturated components are unchanged), and arm outputs are identical. So its effect concentrates near the goal, where the costly overshoots and failed holds occur. Without the last_action compensation the outputs would differ from Fix A in 45-65% of steps, with 3-9% vy/wz sign flips, so the compensation is needed to keep the policy's internal smoothing loop as trained. Next I'll look at the one target failure (rollout 9, stopped by hand after about 99 s, at_goal reached at step 2179 but never held). I'll trace its last 40 s: box errors, mode, contact and executed vs intended commands. That tells me whether its failure matches the distortion and overshoot mechanism Fix A addresses, or something else (box tipped, robot stuck, oscillation at the boundary).

```python
trace(9, 2100, 4946, 125)
p=P[9]; print('final corner_max', p.corner_max.iloc[-1], 'final yaw err deg', p.yaw_err_deg.iloc[-1], 'goal_dist', p.goal_dist.iloc[-1])
print(open(sorted(glob.glob('/data/robot_logs/terminal_*'))[9]).read().splitlines()[-12:])
```