HYPOTHESIS: unknown

The column guide shows that the full command path is logged: hold gate, filter, reference generator, sent arm command and measured joints, with a training-side counterpart for each stage. Next I will read the robot code, to see how the arm commands are timed and sent and how observations are built, and then compare it with the training code.

```python
print(open('/data/robot_code/spot_arm_pose_reach_policy_wrapper.py').read())
```