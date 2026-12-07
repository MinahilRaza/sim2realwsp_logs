HYPOTHESIS: The target environment delays every action by 2 control steps and uses a weaker joint tracking gain (kp about 30 instead of 50); the force-limited handle turn then lags the arm's posture, and the policy, which schedules on posture, withdraws joint 1's push at q1 of 0.85-0.9, before the handle reaches the 1.2 rad that releases the latch.

The grid shows row 1 at 2.5 is acceptable around the target conditions. At the estimated plant (stiffness 30, delay 2) it has an unstable fast mode in 8% of approach and near-approach states and 3% of turn states, against 12%, 18% and 28% for the original, with the hold stable. At stiffness 35-40 it stays below the original's level, and the hold remains stable (0.94-0.98), whereas a factor of 3 makes the hold unstable at stiffness 40 (22-37% of states). With a 3-step delay all candidates, including the original, show the slow mode in about a third of states. On the training plant, 2.5 predicts fast chatter in the door-open hold (73% of states, worst root 1.14), which a factor of 2 avoids. So 2.5 is the largest factor I can justify, and I expect some cost in the training environment.

I will now check the revised edit (row 1 at 2.5 plus the wrist velocity-reading reduction, nothing else) at the level of executed actions on every recorded state in both datasets: per phase, the mean change of each of the 8 commands, the fraction of steps where a command changes sign, and the fraction where the gripper command's sign flips (the gripper responds to sign only). The offline check that should hold before I save: commands other than joint 1 change by less than about 0.03 on average in every phase with essentially no sign flips, and joint 1 changes only where it was unsaturated.

```python
E1 = make_edit4(rows_scale={1: 2.5}, vel_scale={4: 0.65, 6: 0.65})

def action_changes(D, eps, name):
    O_ = D['obs'][eps]; flat = O_.reshape(-1, 64)
    p0 = preclip(W_orig, flat).reshape(O_.shape[0], O_.shape[1], 8); p1 = preclip(E1, flat).reshape(O_.shape[0], O_.shape[1], 8)
    c0, c1 = np.clip(p0, -1, 1), np.clip(p1, -1, 1)
    print(f"\n{name}: executed-action change (edited minus original) by phase")
    for k_, m_ in phase_masks(O_).items():
        if m_.sum() < 20: continue
        d_ = (c1 - c0)[m_]
        flips = (np.sign(c1[m_]) != np.sign(c0[m_])) & (np.abs(c0[m_]) > 0.05)
        print(f"  {k_:26s} n={m_.sum():6d} mean change {np.round(d_.mean(0), 3)}")
        print(f"  {'':26s}            mean |change| {np.round(np.abs(d_).mean(0), 3)}  sign flips (|orig|>0.05) {np.round(flips.mean(0), 3)}  gripper sign flips (any) {np.mean(np.sign(p1[..., 7][m_]) != np.sign(p0[..., 7][m_])):.3f}")
        print(f"  {'':26s}            a1: orig mean {c0[..., 1][m_].mean():+.2f} -> {c1[..., 1][m_].mean():+.2f}; frac |a1|=1: {np.mean(np.abs(c0[..., 1][m_]) >= 1):.2f} -> {np.mean(np.abs(c1[..., 1][m_]) >= 1):.2f}")

action_changes(tg, list(range(20)), "TARGET (20 episodes)")
action_changes(tr, list(range(100)), "TRAINING (100 episodes)")
```