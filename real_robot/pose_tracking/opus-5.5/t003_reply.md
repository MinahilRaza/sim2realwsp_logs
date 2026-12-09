HYPOTHESIS: The robot sends arm commands only every 5th loop step (PUBLISH_FREQ 10 Hz), each as a 0.2 s joint trajectory to a predicted reference. Together with the real arm's latency, this probably adds much more command delay than the 0.04 s seen in training, and the policy's high-gain approach then overshoots and oscillates around the goal.

The control loop shows `pub_every = round(50/10) = 5`, so the arm gets a new command only every 0.1 s. Each command is a single-point trajectory with `ARM_CMD_DURATION = 0.2` s to `arm_ref_predict(0.2)`, which is an extrapolated reference. This differs from training, where the simulated PD follows the reference every 2 ms after a fixed 0.04 s delay. Next I will read the rest of the controller (logging), the policy wrapper (observation construction, action mapping, `arm_ref_predict`, hold gate), and the step-test CSV. Together these should give the effective delay. If the wrapper also changes the observation or action mapping compared with training (e.g. defaults, scaling, error terms), that would add to or change this hypothesis.

```python
print(src[30000:])
wsrc = open('/data/robot_code/spot_arm_pose_reach_policy_wrapper.py').read()
print(wsrc)
```