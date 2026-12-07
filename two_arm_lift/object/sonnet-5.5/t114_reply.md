HYPOTHESIS: The target pot is scaled 1.2x, so its handle bars sit 2.8 cm higher and 1.4 cm farther out. The policy's saturated feedforward approach has no height feedback relative to the handle. Arms therefore end up stuck radially inward of the bar, mostly with a finger on top of the bar, with the policy pushing down harder than outward. A secondary effect: it holds the pot about 2.8 cm lower than in training.

The check on the successful target episodes found a side effect. When the gate fires briefly during the early approach (5-8 steps, as the gripper passes through the window), E6 makes the vertical command more downward (-9 to -12 mm/step). The cause is saturation. The drive direction is "shoulder (joint1) back plus elbow", and during the approach joint1 is saturated (pre-clip about +3), so only the elbow part acts, and alone it moves the gripper down and outward. In stalls the full direction acts and gives the intended lift.

A physically cleaner direction is joint1 alone. Pitching the shoulder back moves the gripper up and toward its own base, which means outward over the bar, exactly the recovery motion. While joint1 is saturated in the approach it has no effect at all, so it cannot accelerate the descent. I'll build E7 variants with a joint1-only drive at amplitudes 1.5/2.0/2.5. For each I'll compare with E6:
- stall forces,
- the aligned-height bins (hover safety),
- the vertical change in the successful episodes' early gate-on steps,
- modelled crossings.

```python
def unit_j1(r, amp): v_ = np.zeros(7); v_[1] = -amp; return v_
def succ_dz(Wx):
    out_ = []
    for e_i in range(20):
        if not tg['success'][e_i]: continue
        for r in (0,1):
            tg_ = first_grasp(tg, e_i, r); Ox = tg['obs'][e_i, :min(tg_,60)]
            gv = gate_vals(Wx, Ox, m=(71,224))[r]; on = np.where(gv>0.5)[0]
            if len(on)==0: continue
            Oo = Ox[on]; out_.append((cart_of(Oo, policy_act(Wx,Oo), r)[:,2]-cart_of(Oo, policy_act(orig,Oo), r)[:,2]).mean()*1000)
    return np.mean(out_), np.min(out_)
for amp in [1.5, 2.0, 2.5]:
    Wx = edit_band4(WB4, vecs={0: unit_j1(0,amp), 1: unit_j1(1,amp)})
    s_ = f'E7 j1 amp {amp}: stall'
    for r in (0,1):
        Ox = tg['obs'][stalled_mask(tg, r)]; Ox = Ox[np.random.default_rng(1).choice(len(Ox),120,replace=False)]
        inward_v = -(Ox[:,13+3*r:15+3*r]); uin = inward_v/np.linalg.norm(inward_v,axis=-1,keepdims=True)
        cw = cart_of(Ox, policy_act(Wx,Ox), r); s_ += f' r{r} z {cw[:,2].mean()*1000:+.1f} out {-(cw[:,:2]*uin).sum(-1).mean()*1000:+.1f};'
    m_, mn_ = succ_dz(Wx)
    print(s_, f'| succ early-gate dz mean {m_:+.1f} min {mn_:+.1f}')
    for l_ in aligned_bins(Wx): print('    ', l_)
    print('    model TG', cross_stats(eval_weights_model(Wx, tg, range(20))[0]))
m_, mn_ = succ_dz(WE6); print(f'E6 succ early-gate dz mean {m_:+.1f} min {mn_:+.1f}')
```