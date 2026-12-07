HYPOTHESIS: The target controller is weaker and delayed (kp ≈ 20 vs 50, 2-step action delay); approach velocities are ~0.72× training and their time pattern differs, and the velocity-driven gripper-close decision fires early/high, so the premature half-closed fingers topple or miss the carton.

In all three residual early-commit states the joint_vel group is still the dominant driver even after rescaling: swapping it with velocities from geometrically matched training states drops pre7 from about +0.9 to −2.5 (joint_acc contributes about +1 as well; everything else is negligible). So at these particular moments the rescaled target velocity vector still looks unlike training — not just smaller but a different pattern (e.g., momentarily stalled or oscillating from the delay). I will compare the per-joint velocities (normalised units, after scaling) at these states against the matched training pool, and plot the velocity time series around the commit in ep10/15/2 versus the matched training episodes to see whether the target arm stalls or oscillates during the approach. If the target velocities show sign reversals/stalls that training never shows, the remaining early closes are a delay-induced trajectory-shape effect that a pure gain fix cannot remove, and I must judge whether it matters for success.

```python
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
mu = NORM['obs_mean'] if isinstance(NORM, dict) else None
print(type(NORM), (list(NORM.keys()) if isinstance(NORM, dict) else None))
```