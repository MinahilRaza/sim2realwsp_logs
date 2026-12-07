HYPOTHESIS: The target gripper is weak (finger speed capped near 0.05 m/s versus 0.157 in training), so finger 0 lags or stalls on the handle while the policy, which reads opening almost only from finger 1, believes the gripper is open and keeps pushing, and later under-commands the pull.

The last run showed the full edit matches the re-read-only edit closely wherever the lag detector is silent (mean action deviation 0.007 in training, 0.009 in target). It also showed 815 training states where the detector fires weakly (at most 0.25) without a real finger lag, and these have a mean handle angle of -0.283 rad. That suggests the handle angle may be negative when turned, in which case my "minus 5*handle_q" gate would have the wrong sign and excite the detector instead of silencing it. I will now reload everything, check the sign distribution of handle_qpos across both data sets, and look at what the detector unit does in those leak states. If handle_qpos is consistently negative when turned, the gate sign needs to flip; if the leaks are small and confined to harmless phases, the edit stands.

```python
import numpy as np, os
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
Otr, Otg = tr['obs'], tg['obs']
Atr, Atg = tr['actions'], tg['actions']
W_orig = {n: load_original(n) for n in NAMES}
W_cur = current_weights()
print('edited tensors:', edited())
for n in NAMES:
    if n in W_cur:
        d = np.asarray(W_cur[n]) - np.asarray(W_orig[n])
        nz = np.argwhere(np.abs(d) > 1e-12)
        print(n, 'changed entries', len(nz), 'max abs change', np.abs(d).max())
        if d.ndim == 2 and len(nz):
            print('   rows', np.unique(nz[:,0])[:12], 'n rows', len(np.unique(nz[:,0])), '| cols', np.unique(nz[:,1])[:12], 'n cols', len(np.unique(nz[:,1])))
        elif len(nz):
            print('   idx', nz[:12].ravel())
# handle angle sign
for name, O in [('train', Otr), ('target', Otg)]:
    hq = O[:, :, 13]; hg = O[:, :, 6]
    print(name, 'handle_q: min %.3f q01 %.3f q50 %.3f q99 %.3f max %.3f' % (hq.min(), np.quantile(hq, .01), np.median(hq), np.quantile(hq, .99), hq.max()),
          '| hinge: min %.3f max %.3f' % (hg.min(), hg.max()))
    print('   frac handle_q < -0.05: %.3f ; frac > 0.05: %.3f' % ((hq < -0.05).mean(), (hq > 0.05).mean()))
# detector unit activation
def fwd(W, O):
    x, pre0, h0, pre1, h1, out = policy_forward(W, O.reshape(-1, 64))
    return x, pre0, h0, pre1, h1, out
for name, O in [('train', Otr), ('target', Otg)]:
    x, pre0, h0, pre1, h1, out = fwd(W_cur, O)
    u = h0[:, 61].reshape(O.shape[0], 500)
    p = pre0[:, 61].reshape(O.shape[0], 500)
    f0 = O[:, :, 60]; f1 = O[:, :, 61]; hq = O[:, :, 13]; hg = O[:, :, 6]
    lag = -(f0 + f1)
    print(name, 'unit61 h: min %.3f q01 %.3f q50 %.3f q99 %.3f max %.3f' % (u.min(), np.quantile(u, .01), np.median(u), np.quantile(u, .99), u.max()))
    print('   pre61 quantiles', np.round(np.quantile(p, [0, .01, .5, .99, 1]), 2))
    # detector normalized 0..1 presumably (h+1)/2
    det = (u + 1) / 2
    for lo, hi in [(-9, -0.3), (-0.3, -0.05), (-0.05, 0.05), (0.05, 0.3), (0.3, 9)]:
        m = (hq >= lo) & (hq < hi)
        if m.sum():
            print('   handle_q in [%.2f,%.2f): n=%d det mean %.3f max %.3f lag mean %.4f max %.4f' % (lo, hi, m.sum(), det[m].mean(), det[m].max(), lag[m].mean(), lag[m].max()))
```