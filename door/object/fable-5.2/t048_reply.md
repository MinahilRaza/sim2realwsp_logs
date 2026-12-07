HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (tip ends ~20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its palm and fingers at the handle site, only catches the lever tip, slips off at about 0.8-1.0 rad of handle turn, and the latch never releases.

The latch mechanism is unchanged: in both environments the door only swings past 0.05 rad once the handle is at 1.13 rad, so the failing target episodes fail because the handle stalls at 0.75-1.08 rad and then springs back. That fits the short-lever diagnosis, but the action statistics raise a concern for the fix: during turning in training, joint 2 is saturated in 90% of steps, so the policy may already be pushing at full authority. Moving the contact point 45 mm closer to the latch axis shortens the moment arm from about 0.125 m to 0.08 m and needs about 1.5x more force for the same handle angle. I will quantify the load from the data: fit a simple free-space response model of joint velocity to action on pre-contact steps (a model of the data, not of the policy), then measure the velocity deficit during turning as a fraction of the commanded authority. If the handle load uses only a small part of the authority, a full 45 mm shift is feasible; if joints are close to stalling, the shift should be smaller or the fix must also increase push effort.

```python
# free-space joint response model: v_{t+1} = alpha*v_t + beta*a_t  (per joint), fitted on pre-contact steps (model of the DATA only)
def stack_free(D, tmax_fn):
    V0, A0, V1 = [], [], []
    O_ = np.asarray(D['obs']); A_ = np.asarray(D['actions'])
    for i in range(O_.shape[0]):
        q = O_[i, :, 13]; h_ = O_[i, :, 6]
        moved = (np.abs(q) > 2e-3) | (np.abs(h_) > 2e-3)
        tc_ = first_idx(moved); tc_ = 60 if tc_ < 0 else tc_
        tt = np.arange(2, max(3, tc_ - 3))
        V0.append(O_[i, tt, 35:42]); A0.append(A_[i, tt, :7]); V1.append(O_[i, tt + 1, 35:42])
    return np.concatenate(V0), np.concatenate(A0), np.concatenate(V1)
V0, A0_, V1 = stack_free(TR, None)
coefs = []
for j in range(7):
    X_ = np.stack([V0[:, j], A0_[:, j]], 1)
    cf_, *_ = np.linalg.lstsq(X_, V1[:, j], rcond=None)
    pred = X_ @ cf_; r2 = 1 - ((V1[:, j] - pred) ** 2).sum() / ((V1[:, j] - V1[:, j].mean()) ** 2).sum()
    coefs.append(cf_); print(f"joint {j+1}: alpha={cf_[0]:.3f} beta={cf_[1]:.4f} -> steady-state speed at a=1: {cf_[1]/(1-cf_[0]):.3f} rad/s | R2={r2:.3f} n={len(X_)}")
coefs = np.array(coefs)
def load_units(O_, A_):
    # residual acceleration in action units: (v1 - alpha v0)/beta - a   (0 = free space; opposite sign to a = load opposing the command)
    v0 = O_[:, :-1, 35:42]; v1 = O_[:, 1:, 35:42]; a = A_[:, :-1, :7]
    return (v1 - coefs[:, 0] * v0) / coefs[:, 1] - a
LU_tr = load_units(obs_trn, act_trn); LU_tg = load_units(obs_tg, act_tg)
qtr = obs_trn[:, :-1, 13]; htr = obs_trn[:, :-1, 6]; qtg = obs_tg[:, :-1, 13]; htg = obs_tg[:, :-1, 6]
print("\nLoad on joints in action units (mean residual), by handle angle bin, door still closed (hinge<0.04). Compare with mean action.")
for nm_, LU, qq, hh, AA, sel_ep in [('train(success)', LU_tr, qtr, htr, act_trn[:, :-1, :7], suc_tr), ('target(all)', LU_tg, qtg, htg, act_tg[:, :-1, :7], np.ones(20, bool))]:
    print(nm_)
    for lo_, hi_ in [(-0.01, 0.01), (0.1, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.1)]:
        mk = (qq > lo_) & (qq < hi_) & (hh < 0.04) & sel_ep[:, None] & (np.arange(499)[None, :] > 5) & (np.arange(499)[None, :] < 200)
        if mk.sum() < 5: continue
        print(f"  q in [{lo_:.1f},{hi_:.1f}) n={mk.sum():5d} | mean a: {np.round(AA[mk].mean(0), 2)} | load: {np.round(LU[mk].mean(0), 2)}")
```