HYPOTHESIS: The target environment's gripper actuates about 3x slower (finger closing/opening ~2 mm/step instead of ~7), so the fingers are still 15-25 mm too wide when the arm starts its timed lift (no grasp, carton tipped) and the release finishes ~13 steps late (carton carried past the compartment edge); the lift itself is partly triggered by finger closing speed, so in some target episodes the reversal also comes late and the hand pushes into the carton.

The lateral-offset idea is not a second mechanism: the carton offset in gripper x at the reversal (target -18 to -51 mm) lies within the training range (median -23, p10 -38), and successes include the largest offsets. So seed 10 failed because the fingers closed onto the carton one or two steps after the hand had started rising at 3-5 mm/step, which means the fingers must be on the carton by the reversal, not shortly after. The table also shows the opposite risk. In seeds 4 and 17 the reversal came 11-12 steps later than in training, the hand went lower and pushed the carton (tilt 16-18 degrees before reversal), and those are the two episodes that later failed at release. Before choosing the offset size I need the tolerance to early closing from the training data itself: do training episodes in which the fingers narrowed early (opening below 60 mm more than 12 steps before the reversal) or had little clearance when passing the carton top succeed less often? If early closing is harmless there, a somewhat larger offset (0.8-0.9) is the safer side; if it hurts, I stay at 0.7.

```python
rows = []
succ_tr = ztr['success']
for e in range(100):
    s_ = int(trD['seed'][e]); trv = ls_all.get((True, s_), None)
    if trv is None: rows.append(dict(seed=s_, succ=int(succ_tr[e]))); continue
    trv = int(trv); o = trD['obs'][e]; w = trD['width'][e]; tgr = int(pfs_tr[e, 1])
    gw_ = w[tgr+2] if tgr >= 0 else np.nan
    seg = w[max(trv-40, 0):trv+6]; hit = np.where(seg < 60)[0]; k60 = (min(40, trv) - hit[0]) if len(hit) else -5
    dtop = o[:, 51] - (o[:, 9] + 0.08); above = np.where(dtop[:trv] > 0.012)[0]; tc = int(above[-1]) + 1 if len(above) else 0
    q = o[:, 10:14]; tilt = np.degrees(np.arccos(np.clip(1 - 2*(q[:, 0]**2 + q[:, 1]**2), -1, 1)))
    a7 = trD['PRE'][e, :, 7]; t = trv
    while t > 0 and a7[t-1] > 0: t -= 1
    rows.append(dict(seed=s_, succ=int(succ_tr[e]), grasp=tgr, trev=trv, gw=gw_, k60=k60, w_cross=w[tc], marg_cross=w[tc]-gw_, k_top=trv-tc, w15=w[trv-15], w10=w[trv-10], w5=w[trv-5], w0=w[trv],
                     gap0=w[trv]-gw_, lead=trv-t, tilt_pre=tilt[max(trv-10, 0):trv+1].max(), grasp_rel=tgr-trv if tgr >= 0 else np.nan, cx=o[1, 7]))
T_tr = pd.DataFrame(rows)
v = T_tr.dropna(subset=['trev'])
print('train episodes with a reversal: %d, success %.2f ; without: %d (success %.2f)' % (len(v), v.succ.mean(), 100-len(v), T_tr[T_tr.trev.isna()].succ.mean() if (100-len(v)) else np.nan))
def by_bins(col, bins):
    c = pd.cut(v[col], bins); g_ = v.groupby(c, observed=True).agg(n=('succ', 'size'), success=('succ', 'mean'), grasp_rate=('grasp', lambda x: (x >= 0).mean()), tilt_pre=('tilt_pre', 'median'))
    print('--- by %s' % col); print(g_.round(2).to_string())
by_bins('k60', [-6, 2, 5, 8, 12, 20, 41])
by_bins('marg_cross', [-30, 8, 14, 20, 26, 60])
by_bins('gap0', [-30, 1, 4, 8, 15, 50])
by_bins('lead', [-1, 2, 4, 6, 9, 40])
by_bins('w15', [30, 60, 66, 72, 78, 81])
print(v[['k60', 'marg_cross', 'gap0', 'lead', 'w15', 'tilt_pre', 'succ']].corr().round(2).to_string())
```