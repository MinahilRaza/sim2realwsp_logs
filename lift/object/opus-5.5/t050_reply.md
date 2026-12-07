HYPOTHESIS: The target cube is larger and much heavier. In carry, the extra payload torque makes the arm sag (about 3.5 mm). The bigger cube also holds the fingers wider than anything seen in training, and the network responds to that by holding the cube lower (median about 4.4 mm, up to 26 mm). Together these put episodes near the 0.84 m threshold.

The decomposition closes: load plus all non-arm perception terms predict a median carry gap of −9.4 mm against −9.2 mm observed, with per-episode agreement in most pairs. So the 7-D equilibrium model is validated. The largest term is the finger-position reading: median +4.4 mm rise if the network saw training-like finger widths, 11–26 mm in eps 0, 8 and 15. That is larger than the load term (−3.5 mm) and very variable. A constant gated feedforward (E1/E2) cannot cover it; E2's extra 0.45·dA buys only ~1.6 mm. So the cause to address is how the network reads finger width when it holds a larger cube. Before designing that fix I need to know:
1. How the normalized finger inputs compare across envs and phases, including whether target carry values fall outside the training range or hit the clip.
2. Which direction the finger effect pushes the arm at equilibrium: height versus lateral or orientation.
3. How much approach-phase actions and the gripper command depend on the finger reading. A recalibration of that input is only acceptable if the open-finger (approach) reading barely matters.

```python
mn, vr, ep_, clp = NORM['obs_mean'], NORM['obs_var'], NORM['epsilon'], NORM['clip_obs']
sd = np.sqrt(vr + ep_)
print('finger qpos mean', mn[gp], 'sd', sd[gp], '| qvel mean', mn[gv], 'sd', sd[gv], 'clip', clp)
for env, O, h in [('train', O_tr, h1tr), ('target', O_tg, h1tg)]:
    ap_ = (h[:,:,125] < -0.9); cr_ = (h[:,:,125] > 0.9) & (O[:,:,2] > 0.83)
    for nm_, m_ in [('approach', ap_), ('carry', cr_)]:
        q = O[m_][:, gp]; xq = (q - mn[gp])/sd[gp]
        print(f' {env:6s} {nm_:8s} gap mm pct5/50/95 {np.percentile(1000*(q[:,0]-q[:,1]),[5,50,95]).round(1)}  x56 pct5/50/95 {np.percentile(xq[:,0],[5,50,95]).round(2)} x57 {np.percentile(xq[:,1],[5,50,95]).round(2)}')
# cube size vs carry finger gap in train (to see how gap scales with cube size)
gaps_tr = np.array([1000*np.median(O_tr[e, carry_sel(O_tr,h1tr,e), 56]-O_tr[e, carry_sel(O_tr,h1tr,e), 57]) if len(carry_sel(O_tr,h1tr,e))>20 else np.nan for e in range(100)])
gaps_tg = np.array([1000*np.median(O_tg[e, carry_sel(O_tg,h1tg,e), 56]-O_tg[e, carry_sel(O_tg,h1tg,e), 57]) if len(carry_sel(O_tg,h1tg,e))>20 else np.nan for e in range(20)])
print('half_tr range', half_tr.min().round(4), half_tr.max().round(4), ' half_tg', half_tg.min().round(4), half_tg.max().round(4))
print('train carry gap/(2*half) pct 5/25/50/75/95', np.nanpercentile(gaps_tr/(2000*half_tr),[5,25,50,75,95]).round(3))
print('target carry gap/(2*half) pct 5/25/50/75/95', np.nanpercentile(gaps_tg/(2000*half_tg),[5,25,50,75,95]).round(3))
# finger-effect action direction and its equilibrium displacement
dAf, disp = [], []
for e in range(20):
    sg = carry_sel(O_tg, h1tg, e); st2 = carry_sel(O_tr, h1tr, e)
    if len(sg) < 50 or len(st2) < 50: continue
    Og_ = O_tg[e, sg]; tw = O_tr[e, st2].mean(0); O2 = Og_.copy(); O2[:, gp] = tw[gp]
    d_ = (np.asarray(policy_forward(orig, O2)[5]) - np.asarray(policy_forward(orig, Og_)[5])).mean(0)
    M = Mmat(Og_); dq_ = -np.linalg.solve(M, d_[:7])
    dAf.append(d_); disp.append(np.r_[Jk[0:3] @ dq_ * 1000, np.degrees(np.linalg.norm(Jk[3:7] @ dq_)*2)])
dAf = np.array(dAf); disp = np.array(disp)
print('finger-effect action (median over eps):', np.median(dAf,0).round(3))
print('equilibrium displacement if train-like fingers: dx,dy,dz mm, rot deg (median):', np.median(disp,0).round(2), ' |dx|,|dy| median', np.median(np.abs(disp[:,:2]),0).round(2))
```