HYPOTHESIS: unknown

The column guide shows the robot has the same command path as training (filter, reference generator, hold gate) plus a "sent_arm" command with a trajectory duration, which suggests the real arm follows a trajectory command rather than a 2 ms PD target; the step test in /data/robot_checks probably quantifies the real arm's latency. I will now read the robot control code, the wrapper, the latency check README and the edit rules to see how commands are sent and timed on the robot. What would point to a cause: a markedly larger delay or slower tracking of the real arm than the 0.04 s / 0.10 s time constant of training, or a mismatch in the observation/action mapping.

```python
print(open('/data/edit_rules.json').read())
print("\n==== robot_checks/README.md ====")
print(open('/data/robot_checks/README.md').read())
print("\n==== config.py ====")
print(open('/data/robot_code/config.py').read())
print("\n==== spot_arm_pose_reach_policy_wrapper.py ====")
print(open('/data/robot_code/spot_arm_pose_reach_policy_wrapper.py').read())
```