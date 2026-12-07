HYPOTHESIS: The target environment delays every action by 2 control steps and uses a weaker joint tracking gain (kp about 30 instead of 50); the force-limited handle turn then lags the freely moving parts of the arm, and the policy, which schedules on posture, withdraws joint 1's push at q1 of 0.85-0.9, before the handle reaches the 1.2 rad that releases the latch; joint 0's pull and joint 5's flexing both work against the turn.

The posture comparison fits this. Over the same stretch of handle travel (0.1 to 0.9 rad) the handle runs at 0.62 of its training speed and the loaded elbow (joint 3) at 0.48, while joints 0, 1 and 2 run at 0.70-0.72 and the unloaded joint 5 at 0.81. At handle 1.0 rad the failing episodes have joint 0 ahead by 0.13 rad, joint 1 by 0.11 and joint 5 by 0.14, with joint 2 pushed back by 0.10. So the free joints run ahead of the handle, and the lag is not specific to joint 1.

The candidate levers are now: a stronger row 1 (extends the push), rows 2 and 3 scaled by the stiffness ratio (restores holding force where unsaturated), and no increase, or a reduction, on rows 0 and 5 (the antagonists). To judge side effects I need to know where each of these commands is saturated in each phase, because scaling changes nothing where the pre-clip value stays beyond the clip. I will tabulate pre-clip quantiles for joints 0, 1, 2, 3 and 5 by phase in both environments. If joint 0 is far above 1 during door opening but below 1 during the turn, a reduction of row 0 would act on the turn and leave the opening untouched; the same logic tells me how much of the approach a stronger row 1 would alter.

```python
def phase_masks(O_):
    h_ = O_[..., 13]; hg_ = O_[..., 6]; d_ = np.linalg.norm(O_[..., 10:13], axis=-1)
    return {'approach far (d>0.06)': (h_ < 0.03) & (d_ > 0.06), 'approach near (d<0.06)': (h_ < 0.03) & (d_ <= 0.06) & (hg_ < 0.01),
            'turn 0.1-0.85': (h_ > 0.1) & (h_ < 0.85) & (hg_ < 0.1), 'turn 0.85-1.2': (h_ >= 0.85) & (h_ < 1.2) & (hg_ < 0.1),
            'opening (hinge 0.1-0.3)': (hg_ >= 0.1) & (hg_ < 0.3), 'open (hinge>0.3)': hg_ >= 0.3}

def preclip_quantiles(D, eps, W, name, joints=(0, 1, 2, 3, 5)):
    O_ = D['obs'][eps]
    pc = preclip(W, O_.reshape(-1, 64)).reshape(O_.shape[0], O_.shape[1], 8)
    print(f"\n{name}: pre-clip quantiles [10%, 50%, 90%] and fraction with |a|<1 (i.e. where a row scale changes the executed action)")
    for k_, m_ in phase_masks(O_).items():
        if m_.sum() < 20: continue
        s_ = f"  {k_:26s} n={m_.sum():6d} "
        for j in joints:
            v_ = pc[..., j][m_]
            q_ = np.percentile(v_, [10, 50, 90])
            s_ += f"| a{j} [{q_[0]:+.2f} {q_[1]:+.2f} {q_[2]:+.2f}] unsat {np.mean(np.abs(v_) < 1):.2f} "
        print(s_)

preclip_quantiles(tr, list(range(100)), W_orig, "TRAINING, original weights")
preclip_quantiles(tg, succ_list, W_orig, "TARGET successes, original weights")
preclip_quantiles(tg, fail_specific, W_orig, "TARGET failures, original weights")
```