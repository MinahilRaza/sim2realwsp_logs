HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m, handles 2.8 cm higher and 1.4 cm further out), so the policy's fixed-timing shoulder descent lands the open gripper on the rim/bar top before it is horizontally aligned (stall), and its absolute hold height leaves the taller pot's bottom too close to the 10 cm threshold.

The kernel state survived, and `/work/edited` equals `best_2`, not `best_1`. The two share the same B (W0 columns 2, 9, 12 and b0) and differ only in the shoulder rows of W2 (max 0.011) and in b2[1], b2[9] (max 0.089). So somewhere in runs 65-80 I re-tuned component A and saved it, but never wrote it into the notes. I will now reconstruct that from the surviving variables (`G_FINAL`, `g_final`, `W_final1`, `W_final2`, `W_fin`, the result dictionaries and any pending notes text). The aim is to recover which gammas or direction `best_2` uses and what predictor numbers justified it. Once that is clear I will write it into `notes.md` so it is not lost again.

```python
import numpy as np, inspect as _insp
def _show(name):
    if name not in globals():
        print(name, ': missing'); return
    v = globals()[name]
    if isinstance(v, dict):
        print(name, 'dict keys:', list(v.keys())[:40])
        for k, x in list(v.items())[:40]:
            if isinstance(x, np.ndarray):
                print('   ', k, 'array', x.shape, (np.round(x, 3) if x.size <= 12 else ''))
            elif isinstance(x, dict):
                print('   ', k, 'dict', {kk: (np.round(vv, 3).tolist() if isinstance(vv, (float, np.floating, np.ndarray)) and np.size(vv) <= 8 else type(vv).__name__) for kk, vv in list(x.items())[:12]})
            else:
                s = repr(x); print('   ', k, s[:300])
    elif isinstance(v, np.ndarray):
        print(name, 'array', v.shape, (np.round(v, 4) if v.size <= 20 else ''))
    elif callable(v):
        try:
            print(name, 'function:\n', _insp.getsource(v)[:1800])
        except Exception as ex_:
            print(name, 'callable (no source)', ex_)
    else:
        print(name, type(v).__name__, repr(v)[:1500])
for nme in ['G_FINAL', 'g_final', 'gam', 'gamB', 'gam0', 'gam_t', 'g_tcal', 'KAPPA', 'notes_add', 'cand', 'best', 'RES_S', 'RES2', 'RES', 'CAL', 'ALT']:
    _show(nme)
for nme in ['W_final1', 'W_final2', 'W_fin', 'W_AB', 'W_AB2', 'W_B', 'W_Bg', 'W_Bv', 'W_Bz']:
    if nme in globals() and isinstance(globals()[nme], dict):
        Wd_ = globals()[nme]
        e_ = {n_: np.load(f'/work/edited/{n_}.npy') if os.path.exists(f'/work/edited/{n_}.npy') else load_original(n_) for n_ in ['W0', 'b0', 'W1', 'b1', 'W2', 'b2']}
        b1_ = {n_: np.load(f'/work/best_1/{n_}.npy') if os.path.exists(f'/work/best_1/{n_}.npy') else load_original(n_) for n_ in ['W0', 'b0', 'W1', 'b1', 'W2', 'b2']}
        try:
            de = max(float(np.abs(np.asarray(Wd_[n_]) - e_[n_]).max()) for n_ in e_)
            db = max(float(np.abs(np.asarray(Wd_[n_]) - b1_[n_]).max()) for n_ in e_)
            print(f'{nme}: max diff to edited {de:.5f}, to best_1 {db:.5f}, b2[1],b2[9] = {Wd_["b2"][1]:.4f}, {Wd_["b2"][9]:.4f}')
        except Exception as ex_:
            print(nme, 'compare failed', ex_, list(Wd_.keys())[:8])
print('orig b2[1], b2[9]:', load_original('b2')[[1, 9]], '| edited:', np.load('/work/edited/b2.npy')[[1, 9]], '| best_1:', np.load('/work/best_1/b2.npy')[[1, 9]])
```