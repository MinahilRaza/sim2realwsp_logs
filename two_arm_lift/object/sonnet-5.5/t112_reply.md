HYPOTHESIS: The target pot is scaled 1.2x, so its handle bars sit 2.8 cm higher and 1.4 cm farther out. The policy's saturated feedforward approach has no height feedback relative to the handle. Arms therefore end up stuck radially inward of the bar, mostly with a finger on top of the bar, with the policy pushing down harder than outward. A secondary effect: it holds the pot about 2.8 cm lower than in training.

The binning shows that E4 has a hover trap. In target states where robot0 is radially aligned 2.5-3.5 cm above the handle, it changes the net vertical command from about -35 to ~0 or slightly upward (+1 to +5 mm/step). There the fingers are in free space above the bar, so an aligned gripper could stall at the top of the window, open, and never grasp. The aligned states 1-2 cm above still descend (-12), and the training-like aligned states (training-as-target) stay downward.

The fix is to taper the drive with height. I'll soften the upper-edge unit (slope 133/m, centred at 2.75 cm), so the gate is about 1 below 2 cm, 0.5 at 2.75 cm and about 0 at 3.5 cm. Stalls (median 1.7-2.0 cm) then keep the full correction, while aligned grippers higher up keep a clear downward command. I'll compare E6 with E4 on:
- the aligned height bins (every bin should now descend clearly);
- stall forces and coverage;
- gate in training (should stay 0);
- modelled hovering.

```python
def edit_band4(W, beta_hi=133.0, hi_c=0.0275, **kw):
    Wn = edit_band3(W, **kw)
    for r, kh_ in ((0,20),(1,41)):
        j = 15+3*r
        Wn['W0'][kh_,:] = 0.0; Wn['W0'][kh_, j] = beta_hi*SD[j]; Wn['b0'][kh_] = beta_hi*(MU[j] + hi_c)
    return Wn
WE6 = edit_band4(WB4)
print('E6:'); [print('  ', l_) for l_ in aligned_bins(WE6)]
for r in (0,1):
    hz = -O_[..., 15+3*r]
    eef_ = O_[..., 54+50*r:57+50*r]; sp = np.zeros(hz.shape); sp[:,1:] = np.linalg.norm(np.diff(eef_, axis=1), axis=-1)
    e_ = 2*O_[...,2] - (O_[...,9]+O_[...,12])/2 - 0.81
    stuck = (sp<0.002)&(O_[...,65+50*r]>0.03)&(e_<0.02)&~ph_[...,2+r]; stuck[:, :30] = False
    gs6 = gate_vals(WE6, O_[stuck], m=(71,224))[r]; gs4 = gate_vals(WE4, O_[stuck], m=(71,224))[r]
    Ox = tg['obs'][stalled_mask(tg, r)]; Ox = Ox[np.random.default_rng(1).choice(len(Ox),120,replace=False)]
    inward_v = -(Ox[:,13+3*r:15+3*r]); uin = inward_v/np.linalg.norm(inward_v,axis=-1,keepdims=True)
    cw = cart_of(Ox, policy_act(WE6,Ox), r)
    print(f'r{r}: stuck mean gate E6 {gs6.mean():.2f} (E4 {gs4.mean():.2f}); stalled cmd E6 z {cw[:,2].mean()*1000:+.1f} out {-(cw[:,:2]*uin).sum(-1).mean()*1000:+.1f}')
print('TR gate max E6:', [float(gate_vals(WE6, tr['obs'].reshape(-1,119)[::3], m=(71,224))[r].max().round(3)) for r in (0,1)])
report(WE6, 'E6')
print('E6 TG', cross_stats(eval_weights_model(WE6, tg, range(20))[0]))
```