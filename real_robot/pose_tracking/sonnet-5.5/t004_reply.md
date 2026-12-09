HYPOTHESIS: The real arm lags the policy's commands much more than the training environment's 0.04 s delay, probably because of how arm commands are sent as long-duration trajectories at a low rate (ARM_CMD_DURATION 0.2 s, PUBLISH_FREQ 10 Hz).

The first part of the controller shows a 0.2 s arm trajectory duration and a 10 Hz publish frequency constant, against a 50 Hz policy and a reference generator that expects the joints to follow at once. I have not yet seen how these constants are used, or the state read timing. Next I will print the rest of the control loop to see how often the arm command is sent, which target is sent (the reference now or a lookahead prediction) and how the goal and observations are updated. The hypothesis would be refuted if the loop sends every step with negligible trajectory lag.

```python
print(src[19000:])
print(open('/data/robot_code/config.py').read())
```