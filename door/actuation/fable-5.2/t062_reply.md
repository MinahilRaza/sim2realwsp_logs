HYPOTHESIS: The target environment delays every action by 2 control steps and uses a weaker joint tracking gain (kp about 30 instead of 50); the force-limited handle turn then lags the freely moving parts of the arm, and the policy, which schedules on posture, withdraws joint 1's push at q1 of 0.85-0.9, before the handle reaches the 1.2 rad that releases the latch; joint 0's pull and joint 5's flexing work against the turn.

Two results. First, reducing all velocity readings is rejected: it raises the antagonists (joint 0 from 0.74 to 0.88 and joint 5 from 0.57 to 0.68 in the mid turn) and lowers joint 2. Second, the two-state model, calibrated so the original weights reproduce each observed stall angle, predicts mean final handle angles of 1.16 for the saved edit, 1.17 for row 1 at 5/3, 1.21 at 2.5 and 1.22 at 3. With row 1 at 2.5, four of seven episodes reach about 1.2 and the two most rotated doors (episodes 5 and 14) stop at 1.14. That is better than the saved edit, but the margin is thin, so I want a second, independent lever.

The antagonists are the candidates. Joints 0 and 5 move almost freely, so in the target they slow by the free-speed ratio (about 0.78, the square root of the stiffness ratio), while loaded handle progress slows by about 0.6. Scaling their rows by the square root of the stiffness ratio would put them back in step with the handle, as in training, and reduce the opposition to the turn. The risk is in other phases, mainly that joint 0 also pulls the door open. I will measure, on target successes, which commands drive the hinge during opening, how long the opening takes and how much time is left, and how joints 0 and 5 behave in the approach. If the opening is fast, with large time margin and driven by several joints, a 22% reduction on row 0 is safe; if it is slow and driven by joint 0 alone, I will leave row 0 untouched and consider row 5 only.

```python
# 1. door opening in target successes: duration, speed, commands
print("door opening in target successes: step at hinge>0.1, at hinge>0.3, steps between, steps left after 0.3; mean executed a0,a1,a2,a3,a5 in between")
for e in succ_list:
    o = obs_t[e]; a = np.clip(act_t[e, :, :7], -1, 1)
    t1_ = cross(o[:, 6], 0.1); t3_ = cross(o[:, 6], 0.3)
    print(f"  ep {e:2d}: t(0.1)={t1_:3d} t(0.3)={t3_:3d}  steps {t3_ - t1_:3d}  left {500 - t3_:3d}  cmds {np.round(a[t1_:t3_, [0, 1, 2, 3, 5]].mean(0), 2)}  final hinge {o[-1, 6]:.3f}  min hinge after {o[t3_:, 6].min():.3f}")

# 2. which commands drive the hinge during opening (same one-step identification, hinge angle as the output)
def innov_hinge(eps, lo=0.08, hi=0.36, D=tg, PL=PL_TG, delay=2):
    A_, B_, C_, E_ = PL['A'], PL['B'], PL['C'], PL['E']; b1, b2 = C_ * B_ - A_ * E_, E_
    X, Y, EP, TH = [], [], [], []
    for e in eps:
        o = D['obs'][e]; a = np.clip(D['actions'][e, :, :7], -1, 1); x = o[:, 6]
        for t in range(delay + 2, 495):
            if lo < o[t, 6] < hi:
                X.append(b1 * a[t - delay] + b2 * a[t - delay + 1]); Y.append((x[t + 2] - x[t + 1]) - A_ * (x[t + 1] - x[t])); EP.append(e); TH.append(o[t, 6])
    return np.array(X), np.array(Y), np.array(EP), np.array(TH)
X, Y, EP, TH = innov_hinge(succ_list)
g_hg, r2_ = fit2(X, Y, EP, TH)
gs_ = np.array([fit2(X, Y, EP, TH, False, EP != e)[0] for e in np.unique(EP)])
print(f"\nhinge response to lagged commands during opening (target successes): n={len(Y)} R2 {r2_:.2f}")
print("  g =", np.round(g_hg, 2)); print("  fold min", np.round(gs_.min(0), 2)); print("  fold max", np.round(gs_.max(0), 2))
hr = [(obs_t[e, cross(obs_t[e, :, 6], 0.3), 6] - obs_t[e, cross(obs_t[e, :, 6], 0.1), 6]) / ((cross(obs_t[e, :, 6], 0.3) - cross(obs_t[e, :, 6], 0.1)) * 0.05) for e in succ_list]
print("  mean hinge rate during opening (rad/s):", np.round(np.mean(hr), 3), " range", np.round([np.min(hr), np.max(hr)], 3))

# 3. approach: travel of joints 0 and 5 and how long their commands are unsaturated
print("\napproach (until handle starts turning), target episodes: steps, joint-0 travel, joint-5 travel, frac |a0|<1, frac |a5|<1, mean |a0|, mean |a5|")
for e in [0, 2, 5, 6, 14, 16]:
    o = obs_t[e]; a = act_t[e]; ts_ = int(np.argmax(np.abs(o[:, 13]) > 0.05))
    print(f"  ep {e:2d}: steps {ts_:3d}  dq0 {o[ts_, 14] - o[0, 14]:+.3f}  dq5 {o[ts_, 19] - o[0, 19]:+.3f}  unsat a0 {np.mean(np.abs(a[:ts_, 0]) < 1):.2f}  unsat a5 {np.mean(np.abs(a[:ts_, 5]) < 1):.2f}  mean|a0| {np.abs(np.clip(a[:ts_, 0], -1, 1)).mean():.2f}  mean|a5| {np.abs(np.clip(a[:ts_, 5], -1, 1)).mean():.2f}")
```