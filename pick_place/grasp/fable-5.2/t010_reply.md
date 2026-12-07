HYPOTHESIS: The target gripper's command integrator is about 3.3x slower, so the grip completes about 10 steps later when closing starts from fully open, and the release completes about 12 steps later (lag 12–23 steps versus 5.5–8 in training), while the arm follows its unchanged schedule; the policy fails whenever it has not pre-closed the fingers during the approach or when the late release carries the carton past the compartment.

The event statistics support this: in training the fingers start to move a median of 7 steps after the open command, in target 12–23 steps (median 19) in the episodes that lifted. In training, the gripper pre-activation ramps down gradually during the carry (median +2.3 twelve steps before the open command, +5 thirty steps before), and during the approach it hovers slightly below zero (median −0.3 to −0.8) before jumping at the firm close. So the policy carries a graded "release soon" and "close soon" signal in its own gripper read-out, which is what an anticipation fix can use. A constant bias cannot fix both transitions because they need opposite shifts, and −2.3 would also endanger weak holds early in the lift (10th percentile about +1.1 to +1.7). I therefore need to know which hidden units carry each ramp. I will decompose the gripper output into per-unit contributions W2[7,u]·h1[u], aligned on the firm close and on the open command in training, and rank units by how much their contribution changes across each transition, to see whether a small, separate set of units drives the release ramp and another the close decision.

```python
def h1_of(O):
    sh = O.shape[:-1]
    return policy_forward(W, O.reshape(-1, 64))[4].reshape(*sh, 256)

H1_tr = h1_of(O_tr); H1_tg = h1_of(O_tg)
w7 = W['W2'][7]; b7 = W['b2'][7]
print('b2[7] =', b7, ' |W2[7]| percentiles 50/90/99/max:', np.percentile(np.abs(w7), [50, 90, 99, 100]))

def aligned_h1(H1, tev, sel, offs):
    out = np.full((sel.sum(), len(offs), 256), np.nan)
    for n, e in enumerate(np.where(sel)[0]):
        for m, k in enumerate(offs):
            t = tev[e] + k
            if 0 <= t < 500: out[n, m] = H1[e, t]
    return out

offs_o = np.array([-40, -30, -20, -12, -6, -2, 0, 3])
Ho = aligned_h1(H1_tr, to_tr, ok_tr, offs_o)          # (n, offs, 256)
Co = np.nanmean(Ho, 0) * w7[None, :]                   # mean contribution per unit at each offset
print('\nmean a7 pre reconstructed at offsets', offs_o, ':', np.round(Co.sum(1) + b7, 2))
d_open = Co[6] - Co[1]                                 # change from -30 to 0
order = np.argsort(d_open)
print('\nRelease ramp: units with most negative change of contribution from open-30 to open+0')
print(' unit   W2[7,u]   contribution at offsets', offs_o, '  | mean h1 at -30, -12, 0')
for u in order[:20]:
    print(f' {u:4d}  {w7[u]:+7.3f}   ' + ' '.join(f'{c:+6.2f}' for c in Co[:, u]) + f'   | {np.nanmean(Ho[:, 1, u]):+.2f} {np.nanmean(Ho[:, 3, u]):+.2f} {np.nanmean(Ho[:, 6, u]):+.2f}')
print(' total change', d_open.sum(), '; top-10 units', d_open[order[:10]].sum(), '; top-20', d_open[order[:20]].sum(), '; top-40', d_open[order[:40]].sum(),
      '; positive part', d_open[d_open > 0].sum(), '; negative part', d_open[d_open < 0].sum())

offs_c = np.array([-30, -20, -12, -6, -2, 0, 2, 4, 8])
Hc = aligned_h1(H1_tr, tc_tr, ok_tr, offs_c)
Cc = np.nanmean(Hc, 0) * w7[None, :]
print('\nmean a7 pre reconstructed at offsets', offs_c, ':', np.round(Cc.sum(1) + b7, 2))
d_close = Cc[7] - Cc[3]                                # change from -6 to +4
order_c = np.argsort(-d_close)
print('\nFirm close: units with most positive change of contribution from close-6 to close+4')
for u in order_c[:20]:
    print(f' {u:4d}  {w7[u]:+7.3f}   ' + ' '.join(f'{c:+6.2f}' for c in Cc[:, u]))
print(' total change', d_close.sum(), '; top-10', d_close[order_c[:10]].sum(), '; top-20', d_close[order_c[:20]].sum(),
      '; positive part', d_close[d_close > 0].sum(), '; negative part', d_close[d_close < 0].sum())
```