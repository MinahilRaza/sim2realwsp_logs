HYPOTHESIS: The robot's control loop sends the arm command only every 5th policy step (10 Hz) as a 0.2 s trajectory through a blocking SDK call, so the arm responds much later and more slowly than the 0.04 s delay of the training rollouts, and the policy then oscillates around goals it reaches.

The control loop confirms three things that differ from the described training path: commands go out at `PUBLISH_FREQ = 10` Hz while the policy runs at 50 Hz, each command is a single-point trajectory of duration 0.2 s aimed at a reference predicted 0.2 s ahead, and both state reading and command sending are blocking calls that may stretch the 20 ms loop period. This is only read from the code so far; I have not yet measured the actual delay or loop period in the logs. Before measuring, I will read the training environment's configuration and actuator files to see exactly what delay, hold gate and reference generator the training side uses. If training uses the same hold gate and reference generator, the remaining difference is the transport and timing, which would support the hypothesis.

```python
print('=== train_env_code/env_config.py ===')
print(open('/data/train_env_code/env_config.py').read())
print('=== train_env_code/robot_and_actuators_cfg.py ===')
print(open('/data/train_env_code/robot_and_actuators_cfg.py').read())
```