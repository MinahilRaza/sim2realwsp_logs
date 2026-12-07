HYPOTHESIS: The network's lift trigger is mainly a "robot0 fingers have stopped" detector on the finger-velocity input plus arm/time cues; the half-speed target gripper makes slowly closing fingers read as stopped, so robot0 lifts before the fingers close on the handle; recalibrating the finger-velocity reading on the hidden units that implement the stop detector (and not on those that use the opening transient as an early-approach clock) should fix the lift timing without disturbing the approach.

The per-unit effects are nearly additive and partly separable: units 52, 114, 22, 18, 180 carry both functions, but a large group (162, 11, 69, 132, 40, 116, 141, 15, 89, 79, 187, 223, 107, 61, …) raises the pre-contact lift metric L substantially with negligible early-approach effect (A_abs ≤ 0.004 rad). I now build the unit-selective edit: scale the robot0 finger-velocity weights by k only for units with L_i > 0.08 and A_abs,i < 0.004 (hand-set thresholds from the table), for k ∈ {3, 4, 5}, and compare it with the uniform edits (k = 2, 2.5, 3) on: (1) the target pre-contact joint-1 sums (all 15 should be ≥ 0), (2) the early-approach joint deviation, (3) per-phase action changes in training. The selective edit succeeds if it reaches the uniform k≈2.5-3 level on (1) with (2) an order of magnitude smaller and (3) no new side effects.

```python
sel_units = R[(R.L>0.08)&(R.A_abs<0.004)].unit.values
print('selected units', len(sel_units), list(sel_units))
print('their summed L (k=3, individual):', R.loc[sel_units].L.sum().round(2), ' summed A_j2:', R.loc[sel_units].A_j2.sum().round(3))
def edit_sel(k, units):
    Wd={n: W[n].copy() for n in NAMES}
    for i in units:
        for jc in cols:
            Wd['b0'][i]+=W['W0'][i,jc]*(k-1)*mu[jc]/np.sqrt(var[jc]+eps); Wd['W0'][i,jc]=k*W['W0'][i,jc]
    return Wd
def per_ep_pre(Wd): return np.array([act(Wd,tg['obs'][j][a:b])[:,1].sum() for j,a,b in pre_idx])
def report(label, Wd):
    s=per_ep_pre(Wd); dv=early_dev(Wd,base_early)
    A0=act(W,tr['obs'].reshape(-1,119)).reshape(100,500,16); Ak=act(Wd,tr['obs'].reshape(-1,119)).reshape(100,500,16); d=np.abs(Ak-A0)
    ph=[d[M_tr==p].mean() for p in range(3)]; fr=[(d[M_tr==p].max(-1)>0.3).mean() for p in range(3)]
    post=np.nanmean(postcontact_sum(tr['obs'],T_tr,Wd))
    print(f'{label:22s}: target pre-contact j1 sums min {s.min():5.1f} mean {s.mean():5.1f} (n<0: {(s<0).sum()}) | early dev j2 {dv[:,2].mean():6.3f} rad, max|dev| {np.abs(dv).max():.3f} | train mean|da| appr/clos/hold {ph[0]:.3f}/{ph[1]:.3f}/{ph[2]:.3f} frac>0.3 {fr[0]:.2f}/{fr[1]:.2f}/{fr[2]:.3f} | train post-contact lift {post:.2f}')
report('original', W)
for k in [2.0,2.5,3.0]: report(f'uniform k={k}', edit_qvel(k))
for k in [3.0,4.0,5.0,6.0]: report(f'selective k={k}', edit_sel(k, sel_units))
```