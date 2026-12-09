HYPOTHESIS: The robot command path (10 Hz SDK trajectory commands of 0.2 s duration to an extrapolated reference, plus real-arm latency) produces a much larger effective lag than training's 0.04 s delay with 500 Hz PD tracking, so the policy over-commands and oscillates or overshoots near the goal.

The training action module has a delay line, gravity feed-forward, a hold gate (`_hold_params`, `_hold_apply_arm`) and a continuous variant of the action term (ContinuousArmJointTargetAction), plus a function that sets six-axis damping. I will print lines 0–455 (delay line, hold parameters, main action term) and 840–1108 (continuous action term, damping configuration) to compare them with the robot wrapper. If the training hold gate uses the same radii and timings as the robot's, the hold gate can be ruled out as the difference.

```python
print('\n'.join(lines[0:440]))
```