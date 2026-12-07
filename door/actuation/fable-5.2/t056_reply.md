HYPOTHESIS: The target environment delays every action by 2 control steps and uses a weaker joint tracking gain (kp about 30 instead of 50); the force-limited handle turn then lags the arm's posture, and the policy, which schedules its behaviour on posture, withdraws joint 1's push (and opens the gripper) at q1 of 0.85-0.9, before the handle reaches the 1.2 rad that releases the latch.

The gripper responds only to the sign of its command (the finger gap changes at about the same rate for commands of -1 and -0.2), and during the turn the policy holds it half open by dithering around zero. In the failing episodes the command drifts negative as the arm over-travels (36% positive, against 50% in successes) and the fingers open fully, with a gap of 0.075 m against 0.050-0.053 m. In training and in target successes the fingers instead close once the door swings. So the opening is commanded by the policy in an out-of-distribution posture; it is a symptom of the lag, not a separate cause.

That leaves the lag itself. I want to see which joints run ahead of the handle in the target. For each matched pair of episodes I will compare all 7 joint angles at equal handle angles (0.3, 0.6, 0.9, 1.0 rad). If the lightly loaded joints 0, 1 and 5 are consistently ahead and the loaded joints 2 and 3 behind, the posture mismatch is a free-speed versus loaded-speed effect, which says where restoring force (rows 1-3) and not adding antagonist speed (rows 0 and 5) should bring the posture back in step. If the differences are small or inconsistent, posture mismatch is not the right frame.

```python
def q_at_handle(D, e, hv):
    o = D['obs'][e]
    idx_ = np.where((o[:, 13] >= hv) & (o[:, 6] < 0.1))[0]
    return (o[idx_[0], 14:21], idx_[0]) if len(idx_) else (None, None)

print("q(target) - q(train) at equal handle angle, same initial state (rad); joints 0..6")
for hv in (0.3, 0.6, 0.9, 1.0):
    dS, dF, adv_tr, adv_tg = [], [], [], []
    for e in range(20):
        if not suc_tr20[e] or e in (9, 11): continue
        qt, tt_ = q_at_handle(tg, e, hv); qr, tr_ = q_at_handle(tr, e, hv)
        if qt is None or qr is None: continue
        (dF if e in fail_specific else dS).append(qt - qr)
    print(f"  handle {hv:.1f}: target successes (n={len(dS)}) {np.round(np.mean(dS, 0), 3)}")
    print(f"              target failures  (n={len(dF)}) {np.round(np.mean(dF, 0), 3)}")

print("\njoint travel between handle 0.1 and 0.9 (rad), mean over the 7 failing initial states:")
trv_t, trv_r, dt_t, dt_r = [], [], [], []
for e in fail_specific:
    q0t, t0t = q_at_handle(tg, e, 0.1); q1t, t1t = q_at_handle(tg, e, 0.9)
    q0r, t0r = q_at_handle(tr, e, 0.1); q1r, t1r = q_at_handle(tr, e, 0.9)
    trv_t.append(q1t - q0t); trv_r.append(q1r - q0r); dt_t.append(t1t - t0t); dt_r.append(t1r - t0r)
trv_t, trv_r = np.mean(trv_t, 0), np.mean(trv_r, 0)
print("  target:", np.round(trv_t, 3), f" steps {np.mean(dt_t):.0f}")
print("  train :", np.round(trv_r, 3), f" steps {np.mean(dt_r):.0f}")
print("  ratio target/train:", np.round(trv_t / trv_r, 2))
print("  mean joint speed target (rad/s):", np.round(trv_t / (np.mean(dt_t) * 0.05), 3), " train:", np.round(trv_r / (np.mean(dt_r) * 0.05), 3))
print("  speed ratio target/train:", np.round((trv_t / np.mean(dt_t)) / (trv_r / np.mean(dt_r)), 2), "  handle speed ratio:", round(np.mean(dt_r) / np.mean(dt_t), 2))
```