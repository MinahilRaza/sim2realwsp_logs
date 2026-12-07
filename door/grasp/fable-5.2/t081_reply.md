HYPOTHESIS: The target environment has a weak, speed-capped gripper (finger speed capped at 0.050 m/s vs up to 0.157 in training), so finger 0 stalls against the handle face while the policy, which reads gripper opening mostly from finger 1, keeps pushing the arm forward and later under-commands the pull.

Run 80 compared the saved edit Q with a variant Q3 that adds a finger-velocity gate (the relief is suppressed while finger 0 is still moving). Q3 leaves the persistent jams (tg5, tg14, tr11) unchanged but removes most of the relief in brief lags where the finger is still opening at the speed cap (tg18/19: depth command +25 to -7). That is arguably better for episodes that already succeed. The cost is a larger relay-off deviation from the reread-only network (mean 0.031 vs about 0.01).

Before deciding between Q and Q3, I need to confirm what is in `/work/edited` after the restart and whether my kernel variables survived. This run checks that `/work/edited` matches `/work/best_3` (Q) and re-verifies the diagnosis numbers from the data. If the finger-speed cap and the finger-0 lag reproduce, the hypothesis stands; if the files differ from `best_3`, I will have to work out which edit is live before going further.

```python
import numpy as np, os, hashlib
# 1. state of kernel and saved edits
print('edited():', edited())
for d in ['best_1', 'best_2', 'best_3', 'edited']:
    p = os.path.join('/work', d)
    print(d, sorted(os.listdir(p)))
def digest(path):
    return hashlib.md5(np.load(path).tobytes()).hexdigest()[:10]
for n in ['W0', 'b0', 'W1', 'b1', 'W2', 'b2']:
    row = [n]
    for d in ['best_1', 'best_2', 'best_3', 'edited']:
        f = os.path.join('/work', d, n + '.npy')
        row.append(digest(f) if os.path.exists(f) else 'none')
    orig = load_original(n)
    cur = load(n)
    row.append('changed entries vs original: %d of %d' % (int((orig != cur).sum()), orig.size))
    print(row)
print('kernel variables present:', [v for v in ['tr', 'tg', 'Q', 'Q3', 'J', 'ux', 'WQ', 'WQ3'] if v in globals()])

# 2. re-verify the core diagnosis numbers from the data
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
otr, otg = tr['obs'], tg['obs']
print('success train (first 20, all):', tr['success'][:20].mean(), tr['success'].mean(), ' target:', tg['success'].mean())
print('target failures:', np.where(tg['success'] == 0)[0], ' train failures:', np.where(tr['success'] == 0)[0])
for nm, o in [('train', otr), ('target', otg)]:
    v = np.abs(o[:, :, 62:64])
    print(nm, 'max |finger vel| f0 f1:', v[..., 0].max().round(4), v[..., 1].max().round(4),
          ' q99:', np.quantile(v[..., 0], 0.99).round(4), np.quantile(v[..., 1], 0.99).round(4))
    lag = -(o[:, :, 60] + o[:, :, 61])
    entry = (o[:, :, 13] < 0.15) & (np.arange(500)[None, :] >= 30)
    print(nm, 'finger lag -(f0+f1) in entry phase: q50 %.4f q95 %.4f max %.4f ; share of entry states with lag > 3.5 mm: %.3f'
          % (np.quantile(lag[entry], 0.5), np.quantile(lag[entry], 0.95), lag[entry].max(), (lag[entry] > 0.0035).mean()))
```