HYPOTHESIS: The robot command path (10 Hz SDK trajectory commands of 0.2 s duration to an extrapolated reference, plus real-arm latency) produces a much larger effective lag than training's 0.04 s delay with 500 Hz PD tracking, so the policy over-commands and oscillates or overshoots near the goal.

The training action term has the same hold gate as the robot (enter 0.02 m, exit 0.04 m, 1.0 rad/s, 0.4 s; the mean action is frozen). It also has the same filter and accel-limited reference with tau 0.10 s, and the same delay-line concept. So the gate and the reference logic match, and the difference must lie downstream (sending and tracking) or in observation timing. Next I will read the rest of the file: ContinuousArmJointTargetAction (the "500 Hz reference" actually used), configure_global_smooth, `_set_six_axis_damping`, and the observation term. These may change how the reference is tracked in training, e.g. reference updated every 2 ms with Kd=4. If they show the reference is advanced per physics substep while the robot advances it per 0.02 s step and then sends it at 10 Hz, that quantifies the timing mismatch.

```python
print('\n'.join(lines[612:800]))
print('\n'.join(lines[900:1108]))
```