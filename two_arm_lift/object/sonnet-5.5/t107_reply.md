HYPOTHESIS: The target pot is scaled 1.2x, so its handle bars sit 2.8 cm higher and 1.4 cm farther out. The policy's saturated feedforward approach has no height feedback relative to the handle, so the outer finger lands on top of the bar (or the inner finger on the rim) about 5 cm inward. The policy then pushes down harder than outward and stays stuck. A secondary effect: it holds the pot about 2.8 cm lower than in training.

E4 is saved and backed up. Two questions remain.
- **Coverage.** My stall definition already required 0-3 cm above the handle. Rim stalls or other stuck configurations might sit outside the 1-3.5 cm window and get no help. I'll take every target arm that is at rest, fingers open, pot on the table, after step 30. I'll tabulate the height above the handle and the inward offset of these states, and give, per failed episode and arm, the fraction of stuck time during which E4's gate is on.
- **Alternatives.** I'll build F = perception-based hold correction (A) plus the same stall band, as a less "override"-like alternative to B's drive, and score B-only, C, E4 and F on the same metrics.

Good coverage means that most stuck time in the failed episodes is gated on.

```python
# 1) coverage of stuck states
O_ = tg['obs']; ph_ = tg['phases']
for r, d_ in ((0,d0t),(1,d1t)):
    hz = -O_[..., 15+3*r]; inward = (-d_[...,1]) if r==0 else d_[...,1]
    eef_ = O_[..., 54+50*r:57+50*r]; sp = np.zeros(hz.shape); sp[:,1:] = np.linalg.norm(np.diff(eef_, axis=1), axis=-1)
    e_ = 2*O_[...,2] - (O_[...,9]+O_[...,12])/2 - 0.81
    stuck = (sp<0.002)&(O_[...,65+50*r]>0.03)&(e_<0.02)&~ph_[...,2+r]; stuck[:, :30] = False
    gv = gate_vals(WE4, O_.reshape(-1,119), m=(71,224))[r].reshape(20,500)
    print(f'r{r}: stuck n {stuck.sum()}; height pct5/50/95 {np.round(np.percentile(hz[stuck],[5,50,95])*100,1)} cm; inward pct5/50/95 {np.round(np.percentile(inward[stuck],[5,50,95])*100,1)}; gate-on frac {np.mean(gv[stuck]>0.5):.2f}')
    per = [(int(tg['seed'][e]), int(stuck[e].sum()), round(float(np.mean(gv[e][stuck[e]]>0.5)),2)) for e in range(20) if stuck[e].sum()>30 and not tg['success'][e]]
    print('   failed eps (seed, stuck steps, gate-on frac):', per)
# 2) alternatives
W_cue_only = edit_drive(orig, k=7, m=150, amps=(0.0,0.0))
WF = edit_band3(edit_perception(W_cue_only))
cands_ = {'B': WB, 'C': WC, 'E4': WE4, 'F=A+band': WF}
for nm_, Wx in cands_.items():
    report(Wx, nm_)
    s_ = '   stall z/out:'
    for r in (0,1):
        Ox = tg['obs'][stalled_mask(tg, r)]; Ox = Ox[np.random.default_rng(1).choice(len(Ox),120,replace=False)]
        inward = -(Ox[:,13+3*r:15+3*r]); uin = inward/np.linalg.norm(inward,axis=-1,keepdims=True)
        cw = cart_of(Ox, policy_act(Wx,Ox), r); s_ += f' r{r} {cw[:,2].mean()*1000:+.1f}/{-(cw[:,:2]*uin).sum(-1).mean()*1000:+.1f}'
    print(s_, '| model TG', cross_stats(eval_weights_model(Wx, tg, range(20))[0]).split('|')[0], '...', cross_stats(eval_weights_model(Wx, tg, range(20))[0]).split('||')[1].split('|')[0])
```