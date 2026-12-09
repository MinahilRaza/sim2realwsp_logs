HYPOTHESIS: The target controller limits the base velocity command to 0.15 (m/s, m/s, rad/s) per component, half of the ±0.3 range the policy was trained with. Every translation and turn is then at most half as fast as the policy expects, so it overruns 60 s; other causes are not excluded yet.

The terminal logs confirm a fixed controller velocity limit of [0.15, 0.15, 0.15]. Apart from that, the only irregular items are one manual stop (r181051_06, Ctrl-C) and a few operator keys while RL was off. Next I will load the push_debug and control_debug CSVs and compare act_vel with cmd_vel and sdk_sent_vel. I will measure how often the limit clips the command, and check the remaining command-path stages (arm targets, arm_q tracking, measured velocities) against the training equivalents (vel_command, walk_cmd_vel, base_lin_vel_b). If cmd_vel = clip(act_vel, ±0.15) and training shows no such clipping, the limit is a confirmed difference. Then I need to check whether it is the main one, for example by comparing realised base speeds and arm tracking.

```python
pf = sorted(glob.glob('/data/robot_logs/push_debug_*.csv'))
cf = sorted(glob.glob('/data/robot_logs/control_debug_*.csv'))
P = [pd.read_csv(f) for f in pf]
C = [pd.read_csv(f) for f in cf]
print(len(P), [len(p) for p in P])
print(list(tg['length']))
c0 = C[5]; p0 = P[5]
print([c for c in c0.columns if not c.startswith(('low.policy','wrapper_out.obs','wrapper_out.raw'))])
print([c for c in p0.columns if not c.startswith(('obs[','push.policy'))])
```