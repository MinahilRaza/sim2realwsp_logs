HYPOTHESIS: The target cube is larger and much heavier. Once grasped, the extra payload pulls the arm down. The policy holds height by proportional feedback, so it carries the cube about 1 cm lower, and episodes near the 0.84 m threshold fail. A smaller share fail from approach collisions.

The saved edit is not E1 (best_1) but best_2. It uses the same grasp-mode-gated term on unit 125, scaled by s_fac ≈ 1.452. Each of the bias and unit-125 terms is 0.726·dA, so carry gets 1.45·dA and approach gets ≈0. My notes don't document best_2. s_fac = 1.452 matches (w_lift + deficit)/w_lift = (0.0689 + 0.0312)/0.0689. So best_2 apparently compensates both the extra weight and the remaining lift deficit from the larger cube's perception. I will rebuild the key numbers in one self-contained run:
- dA, dA_s, Jz, deficit and s_fac;
- the carry-phase lift drive (Jz·a) under original, E1 and E2 in both environments;
- the action change during approach;
- the predicted steady-state rise, using the feedback gain re-estimated from the data.

This confirms best_2 if it raises target carry lift drive to about train level while leaving approach actions unchanged (|Δa| ≲ 0.001).

```python
import numpy as np
tr = dict(np.load('/data/train_rollouts.npz', allow_pickle=True)); tg = dict(np.load('/data/target_rollouts.npz', allow_pickle=True))
print('dA', dA.round(4), '\ndA_s', dA_s.round(4), '\nJz', Jz.round(4), '\nw_lift', w_lift, 'deficit', deficit, 's_fac', s_fac, 'Jz.dA', Jz@dA)
orig = {k: load_original(k) for k in NAMES}
def mk(dir_):
    Wd = dict(orig)
    for k in ['W2','b2']: Wd[k] = np.load(f'/work/{dir_}/{k}.npy')
    return Wd
Ws = {'orig': orig, 'E1': mk('best_1'), 'E2': mk('best_2')}
def run(Wd, O):
    x,p0,h0,p1,h1,out = policy_forward(Wd, O.reshape(-1,60))
    return np.asarray(h1).reshape(O.shape[0],O.shape[1],256), np.asarray(out).reshape(O.shape[0],O.shape[1],8)
res_ = {}
for env, D_ in [('train',tr),('target',tg)]:
    O = D_['obs']; cz = O[:,:,2]
    h1o, ao = run(orig, O)
    carry = (h1o[:,:,125] > 0.9) & (cz > 0.83)
    appr = (h1o[:,:,125] < -0.9)
    line = [env, 'carry n', carry.sum(), 'appr n', appr.sum(), 'cube z carry %.4f' % cz[carry].mean()]
    for nm_, Wd in Ws.items():
        _, a_ = run(Wd, O)
        lift = a_[:,:,:7] @ Jz
        line += [nm_, 'lift %.4f' % lift[carry].mean(), 'appr max|da| %.4f' % (np.abs(a_-ao)[appr].max() if nm_!='orig' else 0)]
    print(*line)
    res_[env] = (carry, cz)
# per-episode final cube z for target and train; carry-height last 100 steps
fz_t = tg['obs'][:, -1, 2]; fz_tr = tr['obs'][:20, -1, 2]
print('target final z', fz_t.round(4)); print('train  final z (eps 0-19)', fz_tr.round(4))
print('target success', tg['success'].astype(int), tg['success'].mean(), 'train success', tr['success'].mean())
```