HYPOTHESIS: The target pot is ~20% larger and heavier (bar/rim/wall 2.8 cm higher, 1.4 cm further out relative to the robots). The policy's approach follows a learned path in its own proprioceptive frame, retracting as a function of absolute height (robot-height → out-command gain ≈ −0.11 to −0.14). It starts 2.8 cm too low and 1.4 cm too far from that path relative to the bar, so it reaches rim level before clearing the wall and wedges.

Run 67 refutes "clearance alone": holding the eef above the rim does not let it keep retracting (crossing still −4.2 to −5.2). That matches run 45: the policy retracts when it perceives itself lower, so keeping it up also stalls the retract. Retraction is tied to proprioceptive height, which is exactly the quantity the perceived translation corrects. The two mechanisms should therefore be complementary:
- the translation (perceived robot −2.8 cm up, −1.4 cm out) puts the policy's path in the right place relative to the real bar and handles the hold height,
- the clearance term stops the feedforward descent from outrunning the retract.

I will test the combination in the surrogate, with stronger out-shifts as a sensitivity check. The concept is confirmed if crossing-out reaches ≳ −2.5 cm in most target starts, with the grasp pose reached, and refuted if crossing stays below −4 cm.

```python
combos = [('transl only', None, dict()), ('transl + clr K2', dict(K=2.0, zc=0.03), dict()),
          ('transl + clr K2 zc3.5', dict(K=2.0, zc=0.035), dict()),
          ('transl(out2.5) + clr K2', dict(K=2.0, zc=0.03), dict(kout=0.025)),
          ('transl(z4) + clr K2', dict(K=2.0, zc=0.03), dict(kz=0.04))]
for nm, ckw, pkw in combos:
    pf = (lambda kw: (lambda O: perceive_ideal(O, **kw)))(pkw)
    for gnm, O0 in [('TGT', O0_tg), ('TRAIN', O0_tr)]:
        TR, AC = surrogate_t(Wo, O0, T=61, act_tf=make_clearance_tf(**ckw) if ckw else None, perceive=pf)
        summarize2(f"{nm} {gnm}", TR, AC)
```