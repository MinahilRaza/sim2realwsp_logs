HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (tip ends ~20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its palm and fingers at the handle site, only catches the lever tip, slips off at about 0.8-1.0 rad of handle turn, and the latch never releases.

The candidate "V1 + L4" is confirmed to be build_from(G_V1, L4, c4): a rank-3 first-layer update that makes the network see the hand displaced 45 mm outward along the lever, with joint angles shifted consistently through a constant averaged inverse Jacobian. Before committing to the shift size I want two physical checks from the data. First, where along the lever the hand sits during turning in each episode, and how that relates to success, in both environments (this sets the right shift and its margin). Second, whether turning the handle with a 1.5x shorter moment arm is feasible, by looking at how saturated the actions are during turning and holding in training. If training successes span roughly -38 to +5 mm relative to the tip and target successes begin near the tip, a 45 mm shift is confirmed; if actions are near saturation during turning, a smaller shift would be safer.

```python
TRd = TR if isinstance(TR, dict) or hasattr(TR, 'keys') else None
obs_tg = np.asarray(TG['obs']); obs_trn = np.asarray(TR['obs']); act_trn = np.asarray(TR['actions']); act_tg = np.asarray(TG['actions'])
suc_tr = np.asarray(TR['success']).astype(bool); suc_tg = np.asarray(TG['success']).astype(bool)
def local_all(D):
    return np.stack([eef_local(D, i) for i in range(D['obs'].shape[0])])
loc_tr = local_all(TR); loc_tg = local_all(TG)          # hand pos in handle frame rel. site: x lever, y normal, z up
print("check lev_tr == loc_tr:", np.abs(lev_tr - loc_tr).max() if lev_tr.shape == loc_tr.shape else 'shape differs')
def turn_x(obs, loc, qlo=0.15, qhi=0.7):
    out = []
    for i in range(obs.shape[0]):
        q = obs[i, :, 13]; mk = (q > qlo) & (q < qhi) & (obs[i, :, 6] < 0.02) & (np.arange(500) < 200)
        out.append(loc[i, mk].mean(0) if mk.sum() else np.full(3, np.nan))
    return np.array(out)
xt_tr = turn_x(obs_trn, loc_tr); xt_tg = turn_x(obs_tg, loc_tg)
print("TRAIN hand x (along lever, mm rel site) during early turn: success mean %.1f sd %.1f min %.1f max %.1f | pctl 5/50/95 %s" % (
    np.nanmean(xt_tr[suc_tr, 0]) * 1e3, np.nanstd(xt_tr[suc_tr, 0]) * 1e3, np.nanmin(xt_tr[suc_tr, 0]) * 1e3, np.nanmax(xt_tr[suc_tr, 0]) * 1e3,
    np.round(np.nanpercentile(xt_tr[suc_tr, 0], [5, 50, 95]) * 1e3, 1)))
print("TRAIN failures: x,y,z mm:", np.round(xt_tr[~suc_tr] * 1e3, 1).tolist(), " qmax:", np.round(obs_trn[~suc_tr, :, 13].max(1), 2))
print("TRAIN success y (normal) mean %.1f sd %.1f, z mean %.1f sd %.1f" % (np.nanmean(xt_tr[suc_tr, 1]) * 1e3, np.nanstd(xt_tr[suc_tr, 1]) * 1e3, np.nanmean(xt_tr[suc_tr, 2]) * 1e3, np.nanstd(xt_tr[suc_tr, 2]) * 1e3))
print("TARGET per episode: ep, success, x,y,z (mm) early turn, qmax, matched train x")
for i in range(20):
    print(f"  ep{i:2d} suc={int(suc_tg[i])} x={xt_tg[i,0]*1e3:6.1f} y={xt_tg[i,1]*1e3:6.1f} z={xt_tg[i,2]*1e3:6.1f} qmax={obs_tg[i,:,13].max():.2f} hinge_end={obs_tg[i,-1,6]:.2f} | train x={xt_tr[i,0]*1e3:6.1f} y={xt_tr[i,1]*1e3:6.1f} z={xt_tr[i,2]*1e3:6.1f} suc={int(suc_tr[i])}")
# action saturation by phase in train (successful episodes)
q_all = obs_trn[:, :, 13]; hg = obs_trn[:, :, 6]
ph = {'turn 0.2<q<0.8': (q_all > 0.2) & (q_all < 0.8) & (hg < 0.02), 'turn 0.8<q<1.3': (q_all > 0.8) & (q_all < 1.3) & (hg < 0.02),
      'q>1.3, hinge<0.05': (q_all > 1.3) & (hg < 0.05), 'pull 0.05<h<0.3': (hg > 0.05) & (hg < 0.3), 'hold h>0.3': hg > 0.3}
for k_, mk in ph.items():
    mk = mk & suc_tr[:, None]; a_ = act_trn[mk]
    print(f"{k_:20s} n={mk.sum():5d} mean|a| per joint {np.round(np.abs(a_[:, :7]).mean(0), 2)} frac |a|>0.95 {np.round((np.abs(a_[:, :7]) > 0.95).mean(0), 2)} grip {a_[:, 7].mean():+.2f}")
```