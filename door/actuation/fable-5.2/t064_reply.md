HYPOTHESIS: The target environment delays every action by 2 control steps and uses a weaker joint tracking gain (kp about 30 instead of 50); the force-limited handle turn then lags the freely moving parts of the arm, and the policy, which schedules on posture, withdraws joint 1's push at q1 of 0.85-0.9, before the handle reaches the 1.2 rad that releases the latch; joint 0's pull and joint 5's flexing work against the turn.

The opening concern is small. In episode 1 the slow creep to 0.369 rad happens with joint 1's command at about zero and joints 2 and 3 saturated, and training ends at a similar angle (0.377), so it is the policy's natural end state reached more slowly, not something row 1 affects. Across the eleven successes, row 1 at 2.5 lowers the predicted opening drive by 1-6%, against 30-60 step openings with about 200 steps to spare. The saved edit's row 0 scaling would raise it by 4-7%, which does not outweigh its cost in the turn.

The open question is whether scaling row 5 down would actually slow the wrist. If the policy regulates the wrist angle by feedback on posture, a smaller row gain only increases the tracking lag slightly and the command recovers, so the benefit I estimated would not materialise. If the wrist command is closer to feed-forward during the turn, the scaling does slow it. I will compute the policy's total sensitivity of each arm command to each joint angle (through all posture-dependent observations) on turn states of the failing episodes. A strongly negative self-sensitivity for joint 5 means feedback regulation, so I would drop that lever; a weak one means it is usable. The same table shows how joint 1's ramp depends on the other joints' positions.

```python
def mean_gains(Wd, S_):
    Kq_l, Kv_l, a_l = [], [], []
    for o in S_:
        a0_, Kq_, Kv_, Ka_ = policy_gains(Wd, o)
        Kq_l.append(Kq_); Kv_l.append(Kv_); a_l.append(a0_[:7])
    return np.mean(a_l, 0), np.mean(Kq_l, 0), np.mean(Kv_l, 0)

rs = np.random.RandomState(2)
O_f = obs_t[fail_specific]
m_mid = (O_f[..., 13] > 0.4) & (O_f[..., 13] < 0.9) & (O_f[..., 6] < 0.1)
m_ramp = (O_f[..., 15] > 0.78) & (O_f[..., 15] < 0.95) & (O_f[..., 13] > 0.9)
S_mid_f = O_f[m_mid][rs.choice(m_mid.sum(), 80, replace=False)]
S_ramp_f = O_f[m_ramp][rs.choice(m_ramp.sum(), 80, replace=False)]
for nm_, S_ in (("mid turn (handle 0.4-0.9)", S_mid_f), ("ramp / over-travel (q1 0.78-0.95)", S_ramp_f)):
    a_m, Kq_m, Kv_m = mean_gains(W_orig, S_)
    print(f"\n{nm_}: mean pre-clip a0..a6 = {np.round(a_m, 2)}")
    print("  d(pre-clip command row i)/d(joint angle j), rad^-1, total through kinematics (rows = commands 0..6):")
    print(np.round(Kq_m, 1))
    print("  d(command i)/d(joint velocity j), (rad/s)^-1:")
    print(np.round(Kv_m, 1))
```