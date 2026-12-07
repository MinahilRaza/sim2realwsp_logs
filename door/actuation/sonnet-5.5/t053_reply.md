The target outcome is almost perfectly separated by door yaw. All 8 reachable failures have yaw 0.863–0.920, and all 11 successes have yaw ≥ 0.938 (ep 9 never reaches the handle, in train either). In training, overall success shows no yaw dependence (mean yaw 0.973 for successes, 0.965 for failures), and train eps 9 and 11, which also fail, are low-yaw.

The yaw effect therefore looks like a force-margin problem. In the target the arm can only deliver about 0.56× the push, so only the doors that are easy to turn survive. The handle turns at about 0.008 rad/step against 0.014 in train, close to that same ratio. The stall at about 1.1 rad then occurs at a posture the policy reads as "pull" because it ignores `handle_qpos`.

To size the margin and decide how much extra push the fix must restore, I'll check how train success and handle-turn timing depend on yaw. That includes the yaws of the 6 train failures. If low-yaw doors are intrinsically slower in train, the target's reduced force will fail exactly those.

```python
O0 = tr['obs'][:,0]
yaw_tr = np.arctan2(O0[:,4]-O0[:,1], O0[:,3]-O0[:,0])
st = tr['success'].astype(bool)
t_h1_tr = np.array([np.argmax(tr['obs'][e,:,13]>1.0) if (tr['obs'][e,:,13]>1.0).any() else -1 for e in range(100)])
t_open_tr = np.array([np.argmax(tr['is_success'][e]) if tr['is_success'][e].any() else -1 for e in range(100)])
# handle turning speed in train between h=0.3 and h=1.0
def turn_rate(o):
    h = o[:,13]
    if not ((h>0.3).any() and (h>1.0).any()): return np.nan
    a, b = np.argmax(h>0.3), np.argmax(h>1.0)
    return 0.7/max(b-a,1)
rate_tr = np.array([turn_rate(tr['obs'][e]) for e in range(100)])
rate_tg = np.array([turn_rate(tg['obs'][e]) for e in range(20)])
print('train failures yaw:', {int(e): round(float(yaw_tr[e]),3) for e in np.where(~st)[0]})
print('yaw range train: %.3f - %.3f ; frac yaw<0.93: %.2f' % (yaw_tr.min(), yaw_tr.max(), (yaw_tr<0.93).mean()))
bins = [0.0, 0.90, 0.93, 0.97, 1.02, 2.0]
print('\nyaw bin       n  succ  t(h>1)med  t_open med  turn-rate(0.3->1.0) rad/step')
for lo, hi in zip(bins[:-1], bins[1:]):
    m = (yaw_tr>=lo)&(yaw_tr<hi)
    if m.sum()==0: continue
    ok = m & st
    print(f'[{lo:.2f},{hi:.2f}) {m.sum():3d}  {st[m].mean():.2f}   {np.median(t_h1_tr[m][t_h1_tr[m]>=0]):6.1f}   {np.median(t_open_tr[ok]):6.1f}    {np.nanmedian(rate_tr[m]):.4f}')
yaw_tg = np.array([yaw_of(tg['obs'][e,0]) for e in range(20)])
print('\nTARGET turn-rate by outcome: succ %.4f  fail(reached) %.4f ; train same eps 0-19: %.4f' % (
    np.nanmean(rate_tg[tg['success'].astype(bool)]), np.nanmean(rate_tg[~tg['success'].astype(bool)]), np.nanmean(rate_tr[:20])))
print('corr(yaw, turn rate) train: %.2f ; target: %.2f' % (np.corrcoef(yaw_tr[~np.isnan(rate_tr)], rate_tr[~np.isnan(rate_tr)])[0,1],
      np.corrcoef(yaw_tg[~np.isnan(rate_tg)], rate_tg[~np.isnan(rate_tg)])[0,1]))
print('pre-clip push-phase intent vs yaw: mean j1 pre-clip when h in[1,1.2], train, low yaw vs high yaw')
for nm_, m in [('yaw<0.93', yaw_tr<0.93), ('yaw>=0.93', yaw_tr>=0.93)]:
    vals = []
    for e in np.where(m)[0]:
        o = tr['obs'][e]; mm = (o[:,13]>1.0)&(o[:,13]<1.2)
        if mm.any(): vals.append(pre(o[mm]).mean(0))
    print(nm_, len(vals), np.round(np.mean(vals,0),2))
```