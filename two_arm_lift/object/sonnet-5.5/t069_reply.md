HYPOTHESIS: The 1.2x larger target pot raises the handle bar by 2.8 cm. The policy's feedforward early descent brings the fingers within 3 cm of the bar at about step 12 in the target (24 in training), while still about 6 cm radially inward (2 cm in training), so they land on the bar or rim. Its configuration-based hold set point is also 2.8 cm too low.

Run 68 showed the approach model reproduces the key crossing feature well:
- Modelled training crossing: step 24-25, radial offset -1.6 / -2.7 cm (recorded: about step 22, -2.7 cm).
- Modelled target crossing: step 13-14, radial offset -5.8 / -6.1 cm (recorded: step 11-12, -5.3 / -6.5 cm).

The logistic fit was over-regularised on the raw-metre feature, so I'll use a binned pooled stuck rate instead. The criterion for a good fix is then concrete: move the target crossing to a training-like step (about 22-25) and radial offset (about -2 to -3 cm), without making arms hover.

I'll score the gated upward drive at the strengths calibrated from hold stiffness (0.42 robot0, 0.60 robot1, ±25%) against the joint-configuration perception shift and their combination, using crossing step, crossing offset, binned stuck probability and hover rate.

```python
bins = [-0.2,-0.07,-0.05,-0.035,-0.02,0.1]
F['rbin'] = pd.cut(F.rad, bins)
tab = F.groupby('rbin',observed=True).agg(n=('stuck','size'), stuck=('stuck','mean'))
print(tab.round(2).T)
rates = tab.stuck.values
def p_stuck_binned(rad):
    i = np.searchsorted(bins, rad) - 1; i = np.clip(i,0,len(rates)-1); return rates[i]
def eval_cross(D, eps, qshift=0.0, amps=(0.0,0.0), T=61):
    tf = (lambda o: perceive_parts(o, qshift, ('q','eef'))) if qshift else (lambda o: o)
    pa = policy_act
    def pa2(W_, obs_):
        a = pa(W_, tf(obs_)).copy()
        a[...,0:7] = np.clip(a[...,0:7] + amps[0]*Jz[0]/np.abs(Jz[0]).max(), -1, 1)
        a[...,8:15] = np.clip(a[...,8:15] + amps[1]*Jz[1]/np.abs(Jz[1]).max(), -1, 1)
        return a
    globals()['policy_act'] = pa2
    try:
        P = {0:[],1:[]}
        for ep in eps:
            trj,_ = model_rollout(Wc, D, ep, T=T); d0,d1 = handle_frame_path(trj); P[0].append(d0); P[1].append(d1)
    finally: globals()['policy_act'] = pa
    s=[]
    for r in (0,1):
        rads=[]; ts=[]; ps=[]; hov=0
        for p in P[r]:
            idx = np.where(p[:,2]<0.03)[0]
            if len(idx)==0: hov+=1; continue
            t=idx[0]; rads.append(p[t,1]); ts.append(t); ps.append(p_stuck_binned(p[t,1]))
        s.append(f'r{r}: t@x {np.mean(ts):5.1f} rad@x {np.mean(rads):+.3f} Pstuck {np.mean(ps):.2f} hover {hov/len(P[r]):.2f}')
    return ' | '.join(s)
print('TRAIN  orig            ', eval_cross(tr, range(30)))
print('TARGET orig            ', eval_cross(tg, range(20)))
for f in [0.75, 1.0, 1.25]:
    print(f'TARGET drive x{f:.2f}      ', eval_cross(tg, range(20), 0.0, (0.42*f, 0.60*f)))
print('TARGET qshift          ', eval_cross(tg, range(20), 0.028))
print('TARGET qshift+drive x.75', eval_cross(tg, range(20), 0.028, (0.42*0.75, 0.60*0.75)))
print('TRAIN  drive x1.0 (ungated check)', eval_cross(tr, range(30), 0.0, (0.42, 0.60)))
```