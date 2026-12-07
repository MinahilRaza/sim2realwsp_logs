HYPOTHESIS: The target pot is about 20% larger and heavier, with a higher rim and handles further out. The policy's approach lands the open fingers on the rim inside the bar and presses down; the heavy pot does not slide, so the gripper parks. The hold set point, tuned to the smaller pot, also leaves the pot only marginally above 10 cm.

The gate never fires in target hold or lifted states (0 of 4496 lifted steps). WG4's slightly worse late target-hold drift therefore comes from model noise and mean-ablation side effects, not from the gate, and it is small (+0.29 versus +0.27 cm at 5 s). In training, though, the gate fires in 6% of robot0's lifted steps, which slightly lowers the modelled training hold (+1.9 versus +2.3 cm for E1). The rim stall can only happen while the pot rests on the table, so I'll add a shared "pot centre below 0.91 m" condition (one extra repurposed layer-0 unit feeding both AND units). That makes the gate a pure approach-phase mechanism. It should leave the approach surrogate unchanged, since the pot never lifts there, remove the gate firing in lifted states in both environments, and bring the training hold closer to E1's. I'll build it (WG5) and check all three.

```python
ZT = 0.91; BT = 300.0
L0U3 = L0U2 + [int(u) for u in np.argsort(score0) if int(u) not in L0U2][:1]
print('L0U3', L0U3, 'extra unit eff appr/hold', np.round(e0a[L0U3[-1]],4), np.round(e0h[L0U3[-1]],4))
def build_gate_band2(Wbase, L0U, L1U, mu0, mu1, k2=4.0, k4=0.5, gam=3.0, bp=300.0):
    W = build_gate_band(Wbase, L0U[:12], L1U, mu0, mu1, k2=k2, k4=k4, gam=gam, bp=bp)
    ut = L0U[12]
    W['b1'] = W['b1'] + W['W1'][:, ut]*mu0[ut]; W['W1'][:, ut] = 0.0     # mean-ablate the extra unit
    w = np.zeros(119); w[2] = -1.0                                         # table_k = tanh(BT*(ZT - pot_z))
    W['W0'][ut, :] = BT*w*s_; W['b0'][ut] = BT*w @ m_ + BT*ZT
    for r in (0,1):
        v = L1U[r]; W['W1'][v, ut] = gam; W['b1'][v] = -6*gam
    return W
def make_gate_band2(k2=4.0, **kw):
    g_, k2_, k4_ = make_gate_band(use_open=False, k2=k2, **kw)
    return (lambda O, r: g_(O, r) * (O[:, 2] < ZT)), k2_, k4_
gate_band_spec5 = make_gate_band2()
WG5 = build_gate_band2(WV, L0U3, L1U2, mu0, mu1)
ref5 = gated_out(WV, Ocat, gate_band_spec5)
_, _, _, _, h1g5, outg5 = policy_forward(WG5, Ocat); h1g5 = np.asarray(h1g5); outg5 = np.clip(np.asarray(outg5), -1, 1)
for r in (0,1):
    Gi = gate_band_spec5[0](Ocat, r); Gb = (h1g5[:, L1U2[r]] + 1)/2
    print(f"WG5 r{r}: corr {np.corrcoef(Gb, Gi)[0,1]:.3f} mean|diff| {np.mean(np.abs(Gb-Gi)):.4f} on-frac ideal {np.mean(Gi>0.5):.3f} built {np.mean(Gb>0.5):.3f}")
for nm_, m__ in [('t<80', tix < 80), ('t>=100', tix >= 100)]:
    d_ = outg5[m__] - ref5[m__]; d4 = outg4[m__] - ref4[m__]
    print(f"  {nm_} side effect rms WG5 {np.sqrt(np.mean(d_**2)):.4f} (WG4 {np.sqrt(np.mean(d4**2)):.4f}) j2 bias {d_[:,1].mean():.3f}/{d_[:,9].mean():.3f}")
for nm_, Oarr in [('TARGET', Otg), ('TRAIN', Otr)]:
    Of_ = Oarr.reshape(-1, 119); lifted_ = Of_[:, 2] > Oarr[0, 0, 2] + 0.02
    _, _, _, _, hh_, _ = policy_forward(WG5, Of_[lifted_]); hh_ = np.asarray(hh_)
    print(nm_, 'WG5 built gate on in lifted steps r0/r1', [round(float(np.mean((hh_[:, L1U2[r]]+1)/2 > 0.5)), 4) for r in (0,1)])
for env_, O_ in [('TG', O0_tg), ('TR', O0_tr)]:
    TR_, AC_ = surrogate_pre(WG5, O_, T=61); summarize4(env_+' WG5', TR_); summarize2(env_+' WG5', TR_, AC_)
for nm_, O0h in [('TARGET', O0h_tg), ('TRAIN', O0h_tr)]:
    Z = surrogate_hold(WG5, O0h, T=100); zm = Z.mean(2)
    print(f"{nm_} hold WG5: rise t30 {np.median(zm[:,29]):.2f} t60 {np.median(zm[:,59]):.2f} t100 {np.median(zm[:,99]):.2f} | r0-r1 {np.median(Z[:,99,0]-Z[:,99,1]):.2f} | late slope {np.median(zm[:,99]-zm[:,89])/10:.4f}")
```