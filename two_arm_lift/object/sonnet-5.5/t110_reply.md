HYPOTHESIS: The target pot is scaled 1.2x, so its handle bars sit 2.8 cm higher and 1.4 cm farther out. The policy's saturated feedforward approach has no height feedback relative to the handle. Arms therefore end up stuck radially inward of the bar, mostly with a finger on top of the bar, with the policy pushing down harder than outward. A secondary effect: it holds the pot about 2.8 cm lower than in training.

The two uncovered modes are harder:
- **Seed 3 (inside the loop).** The arm has descended into the gap between pot wall and bar. The policy pushes down and out against the bar and already intends to close (+0.19), so its gripper intent cannot flag this state. Recovery would need a lift over the bar, which needs radial information the network does not represent.
- **Seeds 7 and 9 (drift up).** The arm rests about 3.7 cm above the handle, presumably on the rim, still commanding a strong down push (-18 mm/step) and almost no outward push.

In all three episodes, however, the arm started in an ordinary covered bar-top stall at t=30 (gate 1.0). With E4 acting from that moment the later trajectory would differ, so these modes are partly downstream of a stall E4 already treats.

A cheap robustness gain is to raise the window's upper edge from 3.5 to 4.5 cm. That covers rim-resting states, and in the target it also starts the descent-slowing drive earlier in the approach. The risk is a hover trap in aligned states 3.5-4.5 cm above the handle. I'll build E5 = E4 with the upper edge at 4.5 cm and check:
- coverage of the stuck time;
- the commanded vertical motion in aligned states where the gate is on;
- modelled crossings and hovering in the target;
- that the gate stays at zero in training.

```python
WE5 = edit_band3(WB4, hi=0.045)
gv5 = gate_vals(WE5, O_.reshape(-1,119), m=(71,224))
for r, d_ in ((0,d0t),(1,d1t)):
    hz = -O_[..., 15+3*r]; inward = (-d_[...,1]) if r==0 else d_[...,1]
    eef_ = O_[..., 54+50*r:57+50*r]; sp = np.zeros(hz.shape); sp[:,1:] = np.linalg.norm(np.diff(eef_, axis=1), axis=-1)
    e_ = 2*O_[...,2] - (O_[...,9]+O_[...,12])/2 - 0.81
    stuck = (sp<0.002)&(O_[...,65+50*r]>0.03)&(e_<0.02)&~ph_[...,2+r]; stuck[:, :30] = False
    g_ = gv5[r].reshape(20,500)
    print(f'E5 r{r}: stuck gate-on frac {np.mean(g_[stuck]>0.5):.2f} (E4 {np.mean(gate_vals(WE4, O_[stuck], m=(71,224))[r]>0.5):.2f})')
    on = (g_>0.5)
    al = on & (np.abs(inward)<0.02)
    if al.sum()>3:
        Ox = O_[al]; Ox = Ox[np.random.default_rng(2).choice(len(Ox), min(100,len(Ox)), replace=False)]
        print(f'   aligned gate-on n {al.sum()}: cmd z orig {cart_of(Ox, policy_act(orig,Ox), r)[:,2].mean()*1000:+.1f} E5 {cart_of(Ox, policy_act(WE5,Ox), r)[:,2].mean()*1000:+.1f}')
    hi_al = on & (np.abs(inward)<0.025) & (hz>0.03)
    if hi_al.sum()>3:
        Ox = O_[hi_al]; Ox = Ox[np.random.default_rng(3).choice(len(Ox), min(100,len(Ox)), replace=False)]
        print(f'   aligned & h>3cm gate-on n {hi_al.sum()}: cmd z orig {cart_of(Ox, policy_act(orig,Ox), r)[:,2].mean()*1000:+.1f} E5 {cart_of(Ox, policy_act(WE5,Ox), r)[:,2].mean()*1000:+.1f}')
print('TR gate max E5:', [float(gate_vals(WE5, tr['obs'].reshape(-1,119)[::3], m=(71,224))[r].max().round(3)) for r in (0,1)])
report(WE5, 'E5')
print('E5 TG', cross_stats(eval_weights_model(WE5, tg, range(20))[0]))
print('E5 TR', cross_stats(eval_weights_model(WE5, tr, range(40))[0]))
```