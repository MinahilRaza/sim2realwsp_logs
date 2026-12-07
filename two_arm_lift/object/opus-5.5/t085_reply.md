HYPOTHESIS: The target pot is about 20% larger and heavier, with handles 2.8 cm higher and 1.4 cm further out. The gripper starts above the pot interior and descends along a mostly feedforward path while moving outward, so its inner finger hits the raised rim and wedges on the bar; the hold set point is also only marginally above the 10 cm threshold.

The surrogate is a free-space joint model plus forward kinematics. `O0_tg` holds 100 synthetic target initial states (the training initial states converted to target pot geometry by `to_target_geom`), which covers more starts than the 20 recorded ones. I'll run the baseline and E1 (WV) for 61 steps on the target and training starts and compare wedge risk and approach metrics. This shows whether E1 changes the approach at all. I expect little approach change and a lower but still meaningful P(wedge); if E1 clearly reduces wedge risk, it is more than a hold fix.

```python
res84 = {}
for nm_, W_, O_ in [('TG base', Wo, O0_tg), ('TG E1', WV, O0_tg), ('TR base', Wo, O0_tr), ('TR E1', WV, O0_tr)]:
    TR_, AC_ = surrogate_pre(W_, O_, T=61)
    res84[nm_] = (TR_, AC_)
    summarize4(nm_, TR_); summarize2(nm_, TR_, AC_)
```