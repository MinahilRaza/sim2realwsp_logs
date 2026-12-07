HYPOTHESIS: The target environment delays every action by 2 control steps and uses a weaker joint tracking gain (kp about 30 instead of 50); the force-limited handle turn then lags the freely moving parts of the arm, and the policy, which schedules on posture, withdraws joint 1's push at q1 of 0.85-0.9, before the handle reaches the 1.2 rad that releases the latch; joint 0's pull and joint 5's flexing work against the turn.

The sensitivities rule out the wrist lever. Joint 5's command is feedback-regulated: its self-sensitivity is -5.2 per radian and it follows joint 1 with +5.9 per radian, so the wrist is slaved to joint 1's progress with a lag of about 0.11 rad. Scaling row 5 down would only add about 0.035 rad of lag before the command recovers, so the benefit would be a fraction of my estimate. I am dropping it.

The table also explains joint 1's ramp: it falls with q1 (-5.9 to -10.2 per radian) and with joint 0's advance (-5.2 to -5.9), and rises as joint 2 is pushed back (+9.2 to +10.8). Joint 0's advance and joint 2's retreat are the same swivel motion, so they largely cancel, and slowing joint 0 would not delay the ramp either.

One mediator remains unchecked: the attribution put about half of the ramp on the finger readings, and the fingers do open as the arm over-travels. I will test this by counterfactual on the over-travel states: restore the finger positions and velocities to their mid-turn values, and separately restore the gripper orientation and the joint-angle inputs, and see how much of joint 1's command comes back. If the finger readings alone restore several tenths, the gripper is a real link in the failure chain; if only about 0.1, the ramp is carried by posture and scaling row 1 remains the only practical lever.

```python
O_f = obs_t[fail_specific]
def states(mask, n=150, seed=3):
    idx_ = np.argwhere(mask); r_ = np.random.RandomState(seed)
    sel_ = idx_[r_.choice(len(idx_), min(n, len(idx_)), replace=False)]
    return O_f[sel_[:, 0], sel_[:, 1]]
m_turn = (O_f[..., 13] > 0.6) & (O_f[..., 13] < 0.95) & (O_f[..., 15] < 0.72) & (O_f[..., 6] < 0.1)
ref = O_f[m_turn]
ref_f = ref[:, 60:64].mean(0)
print("mid-turn reference finger readings (pos1, pos2, vel1, vel2):", np.round(ref_f, 4))

for lo_, hi_ in [(0.80, 0.85), (0.85, 0.90), (0.90, 0.95), (0.95, 1.05)]:
    S_ = states((O_f[..., 15] >= lo_) & (O_f[..., 15] < hi_) & (O_f[..., 13] > 0.9))
    b_ = preclip(W_orig, S_)
    cf1 = S_.copy(); cf1[:, 60:62] = ref_f[:2]; cf1[:, 62:64] = 0.0          # fingers restored to mid-turn, at rest
    cf2 = S_.copy(); cf2[:, 62:64] = 0.0                                      # finger velocities only
    cf3 = S_.copy(); cf3[:, 60:62] = ref_f[:2]                                # finger positions only
    r1_, r2_, r3_ = preclip(W_orig, cf1), preclip(W_orig, cf2), preclip(W_orig, cf3)
    print(f"\nq1 in [{lo_:.2f},{hi_:.2f}): n={len(S_)}, fingers now {np.round(S_[:, 60:62].mean(0), 4)}")
    print(f"  pre-clip a1: recorded {b_[:, 1].mean():+.3f} | fingers restored (pos+vel) {r1_[:, 1].mean():+.3f} | vel only {r2_[:, 1].mean():+.3f} | pos only {r3_[:, 1].mean():+.3f}")
    print(f"  pre-clip a7: recorded {b_[:, 7].mean():+.3f} (frac>0 {np.mean(b_[:, 7] > 0):.2f}) | fingers restored {r1_[:, 7].mean():+.3f} (frac>0 {np.mean(r1_[:, 7] > 0):.2f})")
    print(f"  other commands a0,a2,a3,a5: recorded {np.round(b_[:, [0, 2, 3, 5]].mean(0), 2)} | fingers restored {np.round(r1_[:, [0, 2, 3, 5]].mean(0), 2)}")

# sensitivity of a7 and a1 to the finger gap at mid-turn states
S_ = states(m_turn)
for dg in (-0.01, -0.005, 0.005, 0.01):
    cf = S_.copy(); cf[:, 60] += dg / 2; cf[:, 61] -= dg / 2
    p_ = preclip(W_orig, cf)
    print(f"mid-turn, finger gap changed by {dg*1000:+.0f} mm: a7 {p_[:, 7].mean():+.3f}  a1 {p_[:, 1].mean():+.3f}")
```