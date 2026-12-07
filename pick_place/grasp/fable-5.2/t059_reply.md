HYPOTHESIS: The target gripper actuates about 3.1x slower (integrator step 0.059 instead of 0.183, plus about 2 steps of actuator lag); the policy starts and paces its finger closing for the fast gripper (late for far cartons, throttled by the width regulator for the others), so at the arm reversal the fingers are still well above carton width, the lifting hand tips the carton, and the release is late for the same reason.

The replay gives the reference numbers: with the slow gripper and the original weights the opening is a median 13.8 mm above grasp width at the reversal (17 mm for far cartons) and only 14% of training initial states are within 5 mm, against 83% for the fast-gripper model. A plain output offset of +1.0 brings that to 89% within 5 mm, but narrows the fingers to a median 63 mm (10th percentile 52 mm) when the pads reach the carton top, about 10 mm tighter than training, and it would also delay the release. My arrival-time column is wrong (it picks up early-episode finger motion because the carton stop was applied from step 0), so I will fix that later. To target the edit better than a uniform offset, I now decompose the fully-open closing drive into contributions of individual h1 units: which units build the ramp during the descent, and which units make the drive about 0.65-1.2 lower for far cartons at the same stage. If a small set of units carries each effect, I can adjust their gripper weights specifically.

```python
w7 = np.asarray(W['W2'])[7]; b7 = float(np.asarray(W['b2'])[7])
def open_h1(e, ts):
    oc = D['tr']['obs'][e, ts].copy(); oc[:, 60] = 0.0399; oc[:, 61] = -0.0399; oc[:, 62:64] = 0.0
    return h1_of(W, oc)
ks = [40, 30, 24, 18, 15, 12, 9, 6]
Hk = {k: [] for k in ks}; meta = []
for _, r in ls_tr.iterrows():
    if r.t_rev < 50: continue
    e = int(r.ep); ts = np.array([int(r.t_rev) - k for k in ks])
    H = open_h1(e, ts)
    for i, k in enumerate(ks): Hk[k].append(H[i])
    meta.append(dict(seed=int(r.seed), mx=r.mx))
meta = pd.DataFrame(meta); grp = pd.cut(meta.mx, [-1, 0.06, 0.146, 1], labels=['near', 'mid', 'far']).values
Hk = {k: np.array(v) for k, v in Hk.items()}
print('check: median g at k:', {k: round(float(np.median(Hk[k] @ w7 + b7)), 2) for k in ks})
# (a) ramp: contribution change between k=40 and k=9 per unit (all episodes)
ramp = (Hk[9] - Hk[40]).mean(0) * w7
order = np.argsort(-np.abs(ramp))
print('\n(a) ramp of g from k=40 to k=9: total %.2f; top units (unit, w7, mean h1 at k=40, at k=9, contribution):' % ramp.sum())
for u in order[:16]: print('   u%3d w7=%+.3f  h1: %+.2f -> %+.2f  contrib %+.3f' % (u, w7[u], Hk[40][:, u].mean(), Hk[9][:, u].mean(), ramp[u]))
print('   cumulative share of top 10/20/40 units:', [round(float(ramp[order[:n]].sum()/ramp.sum()), 2) for n in (10, 20, 40)])
# (b) far vs near+mid difference at k=15 and k=12
for k in (18, 15, 12):
    diff = (Hk[k][grp == 'far'].mean(0) - Hk[k][grp != 'far'].mean(0)) * w7
    od = np.argsort(diff)
    print('\n(b) k=%d: g far minus near/mid = %.2f; most negative unit contributions:' % (k, diff.sum()))
    print('   ', [(int(u), round(float(diff[u]), 3)) for u in od[:14]])
    print('    most positive:', [(int(u), round(float(diff[u]), 3)) for u in od[::-1][:8]], ' share of 10 most negative: %.2f' % (diff[od[:10]].sum()/diff.sum()))
```