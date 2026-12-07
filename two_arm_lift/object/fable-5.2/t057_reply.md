HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m), so its handles and rim sit about 2.8 cm higher and 1.4 cm further out; the policy's approach is one fixed diagonal motion timed for the training geometry, so from the same home pose it reaches bar-top height while still about 5 cm inside the handle, lands a finger on the rim or bar top and stalls; its absolute hold height also leaves a thinner lift margin.

Run 56 gave a rebuilt direction `d_B` that behaves as required on the median. It is 1.04 on training early states and 0.97 on target early states, 0.00 in grasp, lift and hold for both environments under B, flat within 0.04 across a +-4.2 cm height sweep, and it has better contrast on aligned-hovering states (0.46, down from 0.58). The remaining problem is spread: in the hold phase the projection has a 5th-95th percentile range of about +-0.13, which at gamma 3.26 is a shoulder perturbation of about +-0.4 for robot0, comparable to the natural 0.23 fluctuation of that command. If that spread is a static per-episode offset it would shift hold heights by a centimetre or more. So I need to know whether it is between-episode or within-episode, and which h1 units carry it. This run decomposes the hold-phase variance of the projection and computes per-unit statistics (early versus late contrast, late-phase standard deviation). The aim is to see whether a direction restricted to units that are nearly constant after the grasp, the units that actually encode "approach phase", can give the same early contrast with a much smaller late footprint. If no such subset exists, I accept `d_B` as is and quantify the hold-height risk.

```python
# 1) is the hold spread of the projection static per episode or fluctuating?
def var_split(P, M):
    eps = [e for e in range(P.shape[0]) if M[e].sum() > 50]
    means = np.array([P[e][M[e]].mean() for e in eps]); within = np.array([P[e][M[e]].std() for e in eps])
    return means.std(), np.median(within), len(eps)
for lab, P, M in (('train hold', PB_tr, M_tr['hold']), ('target hold', PB_tg, M_tg['hold']), ('train lift', PB_tr, M_tr['lift'])):
    bs, ws, n_ = var_split(P, M); print(f'{lab}: between-episode sd of mean {bs:.3f}, within-episode sd (median) {ws:.3f}, n episodes {n_}')
# 2) per-unit statistics under W_B
late_tr = np.concatenate([HB_tr[M_tr[k]] for k in ('grasp', 'lift', 'hold')]); late_tg = np.concatenate([HB_tg[M_tg[k]] for k in ('grasp', 'lift', 'hold')])
rng = np.random.default_rng(1)
late_tr_s = late_tr[rng.choice(len(late_tr), 4000, replace=False)]; late_all_B = np.concatenate([late_tr_s, late_tg])
early_all = np.concatenate([HB_tr[:, 3:13].reshape(-1, 256), HB_tg[:, 3:13].reshape(-1, 256)])
mu_e = early_all.mean(0); sd_e = early_all.std(0); mu_l = late_all_B.mean(0); sd_l = late_all_B.std(0)
contrast_u = mu_e - mu_l
snr_u = np.abs(contrast_u) / (sd_l + 1e-3)
order_u = np.argsort(-snr_u)
print('top units by |early-late| / late sd:')
for u in order_u[:25]:
    print(f'  unit {u:3d}: early {mu_e[u]:+.2f} (sd {sd_e[u]:.2f}) late {mu_l[u]:+.2f} (sd {sd_l[u]:.3f}) close-phase mean {cmB["close_tr"][u]:+.2f} snr {snr_u[u]:.1f} | W2 shoulder weights r0 {W_orig["W2"][1, u]:+.3f} r1 {W_orig["W2"][9, u]:+.3f}')
print('number of units with late sd < 0.05:', (sd_l < 0.05).sum(), '; with late sd < 0.1 and |contrast| > 0.5:', ((sd_l < 0.1) & (np.abs(contrast_u) > 0.5)).sum(), '; |contrast| > 1:', (np.abs(contrast_u) > 1).sum())
# 3) footprint of masked class-mean directions (top-K units by snr), normalised so that the early mean projects to 1 and late mean to 0
for K in (5, 10, 20, 40, 80, 256):
    sel_u = order_u[:K]; dK = np.zeros(256); dK[sel_u] = contrast_u[sel_u]; dK = dK / (dK @ (mu_e - mu_l))
    pe = (early_all - mu_l) @ dK; pl_tr = (late_tr_s - mu_l) @ dK; pl_tg = (late_tg - mu_l) @ dK
    ph_ = (Hf(OH, W_B) - mu_l) @ dK; pcl = (HB_tr[:, 33:42].reshape(-1, 256) - mu_l) @ dK; p2130 = (HB_tr[:, 21:31].reshape(-1, 256) - mu_l) @ dK
    print(f'K={K:3d}: early {pct(pe)} | late train sd {pl_tr.std():.3f} p5/p95 {np.percentile(pl_tr, 5):+.2f}/{np.percentile(pl_tr, 95):+.2f} | late target sd {pl_tg.std():.3f} mean {pl_tg.mean():+.3f} | aligned-hover median {np.median(ph_):+.2f} | train t21-30 median {np.median(p2130):+.2f} | close t33-41 median {np.median(pcl):+.2f}')
print(f'd_B for comparison: late train sd {phiB(late_tr_s).std():.3f}, late target sd {phiB(late_tg).std():.3f}')
```