HYPOTHESIS: The real arm command path adds a delay and distortion that the policy was not trained for: commands go out only every 5th loop step (10 Hz) as a 0.2 s trajectory towards a 0.2 s-ahead reference prediction, behind blocking RPC calls.

The controller sends the arm command only every 5th step, sends the reference predicted 0.2 s ahead instead of the current one, and lets the SDK execute it as a 0.2 s joint trajectory, with a blocking call inside the loop. Next I will read the training environment's configuration, the actuator model and the description of the real arm step test, to see what command path and actuator behaviour training assumed. The hypothesis would be refuted if training models the same low-rate predict-and-send scheme with similar lag.

```python
print(open('/data/train_env_code/env_config.py').read())
print(open('/data/train_env_code/robot_and_actuators_cfg.py').read())
print(open('/data/robot_checks/README.md').read())
```