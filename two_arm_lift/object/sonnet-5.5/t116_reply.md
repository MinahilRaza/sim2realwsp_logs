HYPOTHESIS: The target pot is scaled 1.2x, so its handle bars sit 2.8 cm higher and 1.4 cm farther out. The policy's saturated feedforward approach has no height feedback relative to the handle. Arms therefore end up stuck radially inward of the bar, mostly with a finger on top of the bar, with the policy pushing down harder than outward. A secondary effect: it holds the pot about 2.8 cm lower than in training.

E6 is saved, and its hold component does not disturb grasping. Aligned target grippers just below the window (-1.5 to +1 cm) still descend: -4.6 vs -9.2 mm/step for robot0, -2.9 vs -10.5 for robot1. The gripper-close intent is unchanged (+0.47 vs +0.46). Training is untouched there (-8.5 → -8.5).

The remaining question is robustness: whether E6's behaviour depends on the exact drive amplitude. Contact physics (friction, finger geometry) may differ from my assumptions, so I'll scale the window drive by 0.75× and 1.25×. For each I'll report the stall forces (does the outward push still exceed the downward one at 0.75×?) and the aligned-height bins (does any bin turn upward at 1.25×, i.e. a hover trap?). A wide margin on both sides supports E6 as submitted. A failure on one side would argue for moving the amplitude toward the middle of the safe range.

```python
for sc in [0.75, 1.0, 1.25]:
    Wx = edit_band4(WB4, vecs={0: UPS[0]*1.5*sc, 1: UPS[1]*1.2*sc})
    s_ = f'E6 x{sc}: stall'
    for r in (0,1):
        Ox = tg['obs'][stalled_mask(tg, r)]; Ox = Ox[np.random.default_rng(1).choice(len(Ox),120,replace=False)]
        inward_v = -(Ox[:,13+3*r:15+3*r]); uin = inward_v/np.linalg.norm(inward_v,axis=-1,keepdims=True)
        cw = cart_of(Ox, policy_act(Wx,Ox), r); zz = cw[:,2].mean()*1000; oo = -(cw[:,:2]*uin).sum(-1).mean()*1000
        s_ += f' r{r} z {zz:+.1f} out {oo:+.1f} (out/down {oo/max(-zz,1e-3):.1f} if down);'
    print(s_)
    for l_ in aligned_bins(Wx): print('    ', l_)
```