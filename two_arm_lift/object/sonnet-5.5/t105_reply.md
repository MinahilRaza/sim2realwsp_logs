HYPOTHESIS: The target pot is scaled 1.2x, so its handle bars sit 2.8 cm higher and 1.4 cm farther out. The policy's saturated feedforward approach has no height feedback relative to the handle, so the outer finger lands on top of the bar (or the inner finger on the rim) about 5 cm inward. The policy then pushes down harder than outward and stays stuck. A secondary effect: it holds the pot about 2.8 cm lower than in training.

On a phase-stratified set, mean-ablating the nine current repurposed units costs a mean action change of 0.038. The nine least important units would cost 0.033.

I can also save one unit. The pot-on-table condition can go directly into each robot's lower height-edge unit: the pot-bottom estimate is about 0 while the pot rests on the table and at least 3.3 cm when lifted. A term -β·e therefore switches those units off whenever the pot is up and moves the 1 cm threshold by at most about 0.2 cm while it is down. That removes the separate unit 230.

E4 therefore uses the least disruptive units: cue h0#7 (shared with the hold drive B); height-window units 124 and 20 for robot0, 223 and 41 for robot1; h1 gates 71 and 224, plus B's h1#150. I'll rerun every check:
- cumulative ablation cost,
- gate in training, in target stalls, while lifted and while held,
- stall forces,
- training-action change by phase,
- hold raise,
- modelled crossings.

E4 is preferred if it matches E3's gating and forces at a lower grasp-phase cost.

```python
print('cum E4 units', round(cum_abl([7,124,20,223,41],[150,71,224]),4))
WB4 = edit_drive(orig, k=7, m=150, amps=(0.42,0.60))
def edit_band3(W, kl=(124,223), kh=(20,41), m=(71,224), kc=7, vecs=VE3, lo=0.01, hi=0.035, beta=400.0, beta_e=400.0, gam=3.0, Oref=Osub):
    W = {k_: v.copy() for k_, v in W.items()}
    _,_,H0r,_,H1r,_ = policy_forward(orig, Oref)
    for k_ in list(kl)+list(kh):
        W['b1'] += W['W1'][:,k_]*H0r[:,k_].mean(); W['W1'][:,k_] = 0.0
    for m_ in m:
        W['b2'] += W['W2'][:,m_]*H1r[:,m_].mean(); W['W2'][:,m_] = 0.0
    ecoef = {2: -2.0, 9: 0.5, 12: 0.5}      # e = 2 pot_z - mean(handle z) - 0.81 (pot-bottom height)
    for r in (0,1):
        j = 15+3*r
        # lower edge AND pot on table: pre = beta*(h - lo) - beta_e*e, h = -(SD x + MU)
        W['W0'][kl[r],:] = 0.0; W['W0'][kl[r], j] = -beta*SD[j]
        b_ = -beta*(MU[j] + lo)
        for jj,c_ in ecoef.items(): W['W0'][kl[r], jj] += beta_e*c_*SD[jj]; b_ += beta_e*(c_*MU[jj])
        b_ += beta_e*0.81
        W['b0'][kl[r]] = b_
        W['W0'][kh[r],:] = 0.0; W['W0'][kh[r], j] = beta*SD[j]; W['b0'][kh[r]] = beta*(MU[j] + hi)
        W['W1'][m[r],:] = 0.0; W['W1'][m[r], kl[r]] = gam; W['W1'][m[r], kh[r]] = gam
        W['W1'][m[r], kc] = gam/0.78; W['b1'][m[r]] = -2*gam
        W['W2'][8*r:8*r+7, m[r]] = vecs[r]/2; W['b2'][8*r:8*r+7] += vecs[r]/2
    return W
WE4 = edit_band3(WB4)
print('WB4==WB', all(np.allclose(WB4[k_], WB[k_]) for k_ in NAMES))
for env, D in [('TR',tr),('TG',tg)]:
    ph_ = D['phases']; held_ = ph_[...,2]&ph_[...,3]&ph_[...,4]; lifted_ = ph_[...,4]
    for r in (0,1):
        st_ = stalled_mask(D, r); s_ = f'{env} r{r} E4 gate:'
        for nm_, mm in [('all', np.ones_like(st_)), ('stalled', st_), ('lifted', lifted_), ('held', held_)]:
            if mm.sum()==0: continue
            Ox = D['obs'][mm]; Ox = Ox[::max(1, len(Ox)//1500)]
            s_ += f' {nm_} {gate_vals(WE4, Ox, m=(71,224))[r].mean():.3f}'
        print(s_)
report(WE3, 'E3'); report(WE4, 'E4')
for r in (0,1):
    Ox = tg['obs'][stalled_mask(tg, r)]; Ox = Ox[rng_.choice(len(Ox),150,replace=False)]
    inward = -(Ox[:,13+3*r:15+3*r]); uin = inward/np.linalg.norm(inward,axis=-1,keepdims=True)
    cw = cart_of(Ox, policy_act(WE4,Ox), r); print(f' r{r} stalled E4: z {cw[:,2].mean()*1000:+.1f} out {-(cw[:,:2]*uin).sum(-1).mean()*1000:+.1f}', end=';')
print()
for k_, mm in cats.items():
    Ox = tr['obs'][mm][::7]
    print(f'TR {k_:24s} mean|da| E3 {np.abs(policy_act(WE3,Ox)-policy_act(orig,Ox)).mean():.3f} E4 {np.abs(policy_act(WE4,Ox)-policy_act(orig,Ox)).mean():.3f}')
print('E4 TG', cross_stats(eval_weights_model(WE4, tg, range(20))[0]))
```