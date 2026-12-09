HYPOTHESIS: The robot command path adds a large effective lag: commands are sent only every 0.1 s (10 Hz), as 0.2 s single-point SDK trajectories to an extrapolated reference, plus whatever latency the real arm has. The policy, trained with a 0.04 s delay and a tightly tracking PD at 500 Hz, overshoots and oscillates near the goal.

The wrapper confirms the extra lag. The observation construction looks consistent with training: same defaults, same 5× error, same history refill. A hold gate is enabled by default (enter radius 0.02 m, exit 0.04 m, 0.4 s calm window), and it could interact with oscillations. Next I will read the training environment code: how the delay, action filter, reference generator, PD tracking and hold gate are implemented there. I am searching for keywords so I don't print all 56 KB blindly. If training also had a hold gate with the same settings, the gate is not the difference, and the timing path is the prime suspect.

```python
tsrc = open('/data/train_env_code/action_and_observation_terms.py').read()
csrc = open('/data/train_env_code/env_config.py').read()
rsrc = open('/data/train_env_code/robot_and_actuators_cfg.py').read()
print(rsrc)
print(csrc[:14389])
```