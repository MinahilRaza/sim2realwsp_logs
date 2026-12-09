HYPOTHESIS: The target controller limits the base velocity command to ±0.15 m/s, ±0.15 m/s and ±0.15 rad/s, half of the training range of 0.3. The policy's base motions are therefore attenuated or saturated, which slows pushing and turning and leads to circling and long settle times.

The terminal logs confirm a controller velocity limit of [0.15, 0.15, 0.15]; there are no warnings beyond that. Next I'll load all 16 push_debug and control_debug CSVs and check act_vel → cmd_vel → wrapper vel_target / vel_smoothed → sdk_sent_vel. I'll also measure the robot's actual lin_vel_b and ang_vel_b response. The same chain in training (vel_command → walk_cmd_vel → base_lin_vel_b) tells me whether the clip is the only difference, or whether the gain, delay or arm tracking also differ. If cmd_vel = clip(act_vel, ±0.15) everywhere and the measured velocity tracks cmd_vel, the limit is the main difference.

```python
pdbg = sorted(glob.glob('/data/robot_logs/push_debug_*'))
cdbg = sorted(glob.glob('/data/robot_logs/control_debug_*'))
P = [pd.read_csv(f) for f in pdbg]
C = [pd.read_csv(f) for f in cdbg]
print(P[0].shape, C[0].shape)
pc = [c for c in P[0].columns if not c.startswith('obs[') and not c.startswith('push.policy.s.in')]
cc = [c for c in C[0].columns if not c.startswith('low.policy.s.in') and not c.startswith('wrapper_out.obs')]
print(pc)
print(cc)
```