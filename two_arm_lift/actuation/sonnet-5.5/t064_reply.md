HYPOTHESIS: The target robot0 joint impedance controller has about half the damping on joints 0–3 and 5, while wrist joints 4 and 6 lose less. This nearly doubles the low‑frequency gain from action to joint speed. Saturated reach commands overshoot the handle, and the slow joint‑1 loop in the hold oscillates and drops the pot.

The rebuilt G1 is bit‑identical to the saved edit. It is now saved by run 63 and backed up in best_1. Inputs cannot clip either: the observation clip allows 0.34–0.54 rad/s per robot0 joint, against recorded maxima of 0.24–0.39 rad/s in the target (where the original policy over‑speeds) and lower values in training.

As a final causal check of the submitted weights on the failure situations, I will run counterfactual forward passes on the recorded target states. Across all target steps, I will regress the action change (edited minus original) on robot0 joint velocity. The expected slope is about −1.93·s‑scaled, i.e. strong braking proportional to speed, with joint 1 braking harder above about 0.15 rad/s. I will also look at two concrete moments:
- the overshooting reach of failed episode 5 (steps 5–15);
- the slow joint‑1 hold oscillation of failed episode 8.

In both, the edited action should oppose the joint‑1 velocity. If the slopes and signs match, the weights implement the intended physical compensation on exactly the states where the original policy failed.

```python
A_o = policy_act(Worig, Otg_); A_e = policy_act(Wg1, Otg_); dAe = A_e - A_o
print('slope of (a_edit - a_orig) vs v per robot0 joint on target states (|v|<0.12 / v>0.18 for j1):')
for j in range(7):
    m_ = np.abs(vT[:,j]) < 0.12
    sl = np.polyfit(vT[m_,j], dAe[m_,j], 1)[0]
    print('  j%d slope %.2f  corr %.2f' % (j, sl, np.corrcoef(vT[:,j], dAe[:,j])[0,1]))
m_hi = vT[:,1] > 0.18
print('j1 fast (v1>0.18, n=%d): mean v1 %.3f, orig a1 %.2f -> edited a1 %.2f' % (m_hi.sum(), vT[m_hi,1].mean(), A_o[m_hi,1].mean(), A_e[m_hi,1].mean()))
for ep, t0_, t1_ in [(5, 5, 16), (8, 200, 212)]:
    idx_ = ep*500 + np.arange(t0_, t1_)
    print('ep %d steps %d-%d: v1' % (ep, t0_, t1_-1), vT[idx_,1].round(3))
    print('     a1 orig', A_o[idx_,1].round(2)); print('     a1 edit', A_e[idx_,1].round(2))
```