HYPOTHESIS: The target cube is larger and much heavier. In carry, the extra payload torque makes the arm sag (~3.5 mm). The bigger cube also stops the fingers earlier, so they read less closed than the network learned for a held cube, and it holds the cube lower (median ~4.4 mm, up to 26 mm). ep2 fails separately from an approach collision.

Both plain finger recalibrations are rejected. They change approach-phase actions by a mean of 0.07–0.12, p99 0.2–0.33, because approach behaviour depends strongly on the open-finger reading. They also raise carry height by only 2–3 mm. E1 and E2 leave approach unchanged (p99 ≤ 0.005) and do not touch the gripper command, but they give only 3.5–5 mm of rise. A recalibration that respects the physics should keep the fully open reading fixed. The bigger cube changes only how far the fingers can close before they touch it. Per finger that closure is 39.95 − 21.0 ≈ 19 mm for a training cube and 39.95 − 24.5 ≈ 15.5 mm for a target cube, so the closure distance from fully open should be scaled by k ≈ 1.23. In normalized units this is x' = x_open + k·(x − x_open): W0 finger columns × k, with a matching b0 shift. The fully open state is unchanged, and a held target cube reads like a held training cube. I will check the open-finger value in the data, build this R_clo edit (alone and with E1), and run the same full evaluation. It is supported if approach changes stay near E1's level, closing timing is unchanged, the carry gripper command does not weaken, and carry rise is clearly larger than E1 alone.

```python
q_all = np.concatenate([O_tr[:,:,gp].reshape(-1,2), O_tg[:,:,gp].reshape(-1,2)])
q_open = np.array([np.percentile(q_all[:,0], 99.5), np.percentile(q_all[:,1], 0.5)])
print('open finger readings (99.5 pct):', q_open.round(5), ' max/min', q_all[:,0].max().round(5), q_all[:,1].min().round(5))
x_open = (q_open - mn[gp])/sd[gp]
clo_tr = (q_open[0] - half_tr.mean()); clo_tg = (q_open[0] - half_tg.mean())
k_clo = clo_tr/clo_tg
print('mean half train %.4f target %.4f -> closure per finger train %.2f mm target %.2f mm, k = %.3f' % (half_tr.mean(), half_tg.mean(), 1000*clo_tr, 1000*clo_tg, k_clo))
# check that held-cube finger position ~ half (face-on) in carry: median per-finger q56 vs half
q56_tr = np.array([np.median(O_tr[e, carry_sel(O_tr,h1tr,e), 56]) if len(carry_sel(O_tr,h1tr,e))>20 else np.nan for e in range(100)])
print('train carry q56/half median %.3f' % np.nanmedian(q56_tr/half_tr))
def W_clo(k_, base=None):
    Wd = dict(base if base is not None else orig); W0n = W0_o.copy(); b0n = b0_o.copy()
    for jj, i in enumerate((i56, i57)):
        W0n[:, i] = W0_o[:, i]*k_
        b0n = b0n + W0_o[:, i]*(1-k_)*x_open[jj]
    Wd['W0'] = W0n; Wd['b0'] = b0n; return Wd
for lab_, Wd in [('R_clo', W_clo(k_clo)), ('E1+R_clo', W_clo(k_clo, Ws['E1']))]:
    evaluate(Wd, lab_)
```