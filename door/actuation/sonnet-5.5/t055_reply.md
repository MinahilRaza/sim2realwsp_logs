The yaw-binned training data confirms a thin force margin for low-yaw doors, even in training.

- **Turn rate.** It drops with yaw (r = +0.84), from 0.0159 rad/step at yaw ≥ 1.02 to 0.0123 at yaw < 0.90.
- **Success.** Training success is 90–93% at low yaw, a bit below the 94–100% elsewhere.
- **Target rates.** The matched target episodes turn at 0.0089 (succeed) or 0.0072 (stall) rad/step against 0.0144 in training, i.e. 0.5–0.62×. Stalls therefore happen when the push falls to about 0.6× of what a low-yaw door needs.
- **Posture lead.** At the moment the handle crosses 1.0 rad, the failing target episodes already have the arm further along its path (q0 0.33–0.41, q1 0.70–0.82) than the successes (q0 0.18–0.30, q1 0.53–0.68). The posture-keyed policy then reads "pull".

The first candidate is gain compensation: scale the joint action rows so the pushing torque matches training, since static torque scales as kp′/kp ≈ 0.56. The clip at ±1 limits what this can give. To size the benefit offline, I'll fit a simple data model of handle-turn velocity on the delayed joint actions in the turn phase, separately for train and target. If the fitted coefficients are about 0.55–0.65× smaller in the target, that supports force-limited turning. Applying the fitted target coefficients to the clipped, g-scaled actions on recorded target frames then predicts the turn-rate gain.

```python
def collect(obs, act, delay, hlo=0.15, hhi=1.0, dmax=0.04):
    X, y, ep_id = [], [], []
    for e in range(obs.shape[0]):
        for t in range(max(delay,1), 499):
            h0 = obs[e,t,13]
            if hlo < h0 < hhi and np.linalg.norm(obs[e,t,10:13]) < dmax:
                X.append(act[e,t-delay,:7]); y.append(obs[e,t+1,13]-h0); ep_id.append(e)
    return np.array(X), np.array(y), np.array(ep_id)
Xtr_, ytr_, _ = collect(tr['obs'], tr['actions'], 0)
Xtg_, ytg_, etg_ = collect(tg['obs'], tg['actions'], 2)
def lsq(X, y):
    A = np.c_[X, np.ones(len(X))]
    b, *_ = np.linalg.lstsq(A, y, rcond=None)
    r2 = 1 - ((y-A@b)**2).sum()/((y-y.mean())**2).sum()
    return b, r2
b_tr, r2_tr = lsq(Xtr_, ytr_); b_tg, r2_tg = lsq(Xtg_, ytg_)
print('n frames train %d target %d' % (len(ytr_), len(ytg_)))
print('beta train  ', np.round(b_tr[:7],4), 'icpt %.4f' % b_tr[7], 'R2 %.2f' % r2_tr, ' mean dh %.4f' % ytr_.mean())
print('beta target ', np.round(b_tg[:7],4), 'icpt %.4f' % b_tg[7], 'R2 %.2f' % r2_tg, ' mean dh %.4f' % ytg_.mean())
print('ratio target/train per joint', np.round(b_tg[:7]/np.where(np.abs(b_tr[:7])>1e-4, b_tr[:7], np.nan),2))

# predicted turn-rate change if the policy's joint outputs are scaled by g (target frames in turn phase, delay ignored for the static estimate)
rows_t = []
for e in range(20):
    o = tg['obs'][e]
    m = (o[:,13]>0.15)&(o[:,13]<1.0)&(np.linalg.norm(o[:,10:13],axis=1)<0.04)
    if m.any(): rows_t.append((e, o[m]))
Wc = {n: load(n) for n in NAMES}
def pred_dh(frames, g, b):
    p = np.asarray(policy_forward(Wc, frames)[5])[:, :7]
    return (np.clip(g*p, -1, 1) @ b[:7]).mean()
print('\npredicted mean dh/step in turn phase (target frames, beta_target) for gain g on joints 0-6:')
base_dh = np.mean([pred_dh(f, 1.0, b_tg) for _, f in rows_t])
for g in [1.0, 1.2, 1.4, 1.6, 1.8, 2.2, 3.0]:
    v = np.mean([pred_dh(f, g, b_tg) for _, f in rows_t])
    print(f' g={g:3.1f}  dh={v:.4f}  ratio vs g=1: {v/base_dh:.2f}')
# fraction of unsaturated output magnitude in turn phase
P = np.concatenate([np.asarray(policy_forward(Wc, f)[5])[:,:7] for _, f in rows_t])
print('frac |pre|>1 per joint (target turn-phase frames):', np.round((np.abs(P)>1).mean(0),2))
print('mean |pre| per joint:', np.round(np.abs(P).mean(0),2))
```