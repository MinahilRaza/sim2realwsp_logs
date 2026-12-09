HYPOTHESIS: the policy's velocity-feedback loop has a small stability margin; the real sim plant (2-step delay + reference generator + PD-tracked joints with smooth second-order velocity) keeps it stable, whereas my surrogate's first-order tracker produces velocity that jumps within a step (over-stiff, phase-leading velocity) and spuriously destabilizes it — so the joint-tracking model must be made second-order and fitted to the training data before the surrogate can serve as a control

The training data confirm the documented structure (reference_goal = filtered_goal delayed 2 steps, ref-gen replica exact to 1e-7, joints lag the reference by ~1 step), so my sim surrogate's only unverified element is the joint tracking: a tau=0.02 first-order model reproduces positions but generates velocities that respond instantly to the reference. I now read the actuator configuration in the training env code and fit a second-order tracking model (q'' = wn²(ref − q) − 2ζwn q') to the recorded reference_q → arm_q, arm_qd by multi-step simulation at a 2 ms substep, scoring both position and velocity R². Confirmation: a second-order model with clearly better velocity R² than the first-order model; the sim surrogate with that model should then agree with the recorded training outcomes.

```python
src_act = open('/data/train_env_code/robot_and_actuators_cfg.py').read()
print(src_act[:3900])
```