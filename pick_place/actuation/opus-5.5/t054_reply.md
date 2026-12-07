HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo that responds about half as strongly per step. The policy's joint_vel readings (its arm feedback and its "still travelling → keep the gripper open" cue) are therefore miscalibrated, so it closes the gripper early on the slow, delayed approach and pushes or topples the carton.

The kinematic maps are per-episode regressions of eef pose and lagged carton-relative features on joint-position features, fitted on pre-grasp, pre-tip data. For the 80 extra initial states (train eps 20–99) I can fit the same map from the train rollout alone, since the carton pose is the same. I will first validate this on eps 0–19 by comparing the target-plant arrival probe run with the original maps (fitted from both environments) against maps fitted from train data only. If the outcomes (opening at arrival, narrow counts) agree closely, I can trust the train-only maps for eps 20–99. I will then compare orig, vel ×1.4 and vel ×1.9 over 100 initial states in the target plant. A substantial, consistent reduction in narrow arrivals across the 80 new states would support the recalibration as a robust fix. A benefit confined to the 20 recorded states would refute that.

```python
def km_trainonly(e, lam=1e-4):
    pf = tr['phase_first_step']; obs = obs_tr
    end = pf[e, 1] if pf[e, 1] >= 0 else 500
    tipped = np.where(tilt(obs[e:e+1])[0] < 0.95)[0]; end = min(end, tipped[0] if len(tipped) else 500)
    q = obs[e, 1:end, jp]; qm = obs[e, 0:end-1, jp]
    Q = np.c_[np.ones(len(q)), q, np.cos(q), np.sin(q)]; Qm = np.c_[np.ones(len(qm)), qm, np.cos(qm), np.sin(qm)]
    Y = obs[e, 1:end][:, KIN]; Yl = obs[e, 1:end][:, LAG]
    R = lam * np.eye(Q.shape[1]); R[0, 0] = 0
    Lk = np.linalg.solve(Q.T @ Q + R, Q.T @ Y); Ll = np.linalg.solve(Qm.T @ Qm + R, Qm.T @ Yl)
    return Lk, Ll
def arrival_probe2(Wd, e, env, src_obs, src_act, maps, t0=10, K=200):
    JM = JM_tg if env == 'tg' else JM_tr; d = 2 if env == 'tg' else 0
    (p_df, q_df), (r1, s1, u1) = FD[env]; Lk, Ll = maps
    o = src_obs[e, t0].copy(); q = o[jp].copy(); vel = o[OBS_FIELDS['joint_vel']].copy(); qprev = src_obs[e, t0-1, jp].copy()
    c = recon_c(src_act[e:e+1], d)[0, t0]; f1 = o[60]; dfp = src_obs[e, t0, 60] - src_obs[e, t0-1, 60]
    queue = [src_act[e, t0-k] for k in range(d, 0, -1)]
    feat = lambda qq: np.r_[1, qq, np.cos(qq), np.sin(qq)]
    opens = []
    for k in range(K):
        a = policy_x(Wd, o); queue.append(a); aa = queue.pop(0)
        vel_n = JM[:, 0, 0]*vel + JM[:, 0, 1]*aa[:7]; acc_n = JM[:, 1, 0]*vel + JM[:, 1, 1]*aa[:7]; q_n = q + JM[:, 2, 0]*vel + JM[:, 2, 1]*aa[:7]
        c = np.clip(c + 0.25*np.sign(aa[7]), -1, 1); tgt = 0.02*(1-c)
        df = p_df*dfp + q_df*(tgt - f1); f1n = np.clip(f1 + df, 0, 0.04); df = f1n - f1
        fv = r1*df + s1*dfp + u1*(tgt - f1n)
        qprev, q, vel, f1, dfp = q, q_n, vel_n, f1n, df
        o = o.copy(); o[jp] = q; o[OBS_FIELDS['joint_pos_cos']] = np.cos(q); o[OBS_FIELDS['joint_pos_sin']] = np.sin(q)
        o[OBS_FIELDS['joint_vel']] = vel; o[OBS_FIELDS['joint_acc']] = acc_n
        o[KIN] = feat(q) @ Lk; o[LAG] = feat(qprev) @ Ll
        o[60], o[61], o[62], o[63] = f1, -f1, fv, -fv
        opens.append(2*f1)
        rel = o[49:52] - o[7:10]
        if rel[2] < 0.09 and np.linalg.norm(rel[:2]) < 0.04:
            return t0+k+1, 2*f1*1000, np.linalg.norm(rel[:2])*100, min(opens[-10:])*1000
    return -1, np.nan, np.nan, np.nan
KMT = {e: km_trainonly(e) for e in range(100)}
def summ100(Wd, env, eps, maps):
    r_ = np.array([arrival_probe2(Wd, e, env, obs_tr, act_tr, maps[e] if not isinstance(maps[e], tuple) or len(maps[e]) == 2 else maps[e][:2]) for e in eps])
    ok = r_[:, 0] >= 0
    return r_, dict(arr=int(ok.sum()), n=len(eps), med=float(np.median(r_[ok, 0])) if ok.any() else np.nan, open_med=round(float(np.nanmedian(r_[:, 1])), 1),
                    lt55=int((r_[ok, 1] < 55).sum()), min10_lt50=int((r_[ok, 3] < 50).sum()), lat=round(float(np.nanmedian(r_[:, 2])), 2))
# validation on eps 0-19, train src, target plant: KM (both-env maps) vs train-only maps
for nm_, Wd_ in [('orig', W), ('vel1.9', make_edit({'joint_vel': 1.9}))]:
    rA, sA = summ100(Wd_, 'tg', range(20), {e: KM[e][:2] for e in range(20)})
    rB, sB = summ100(Wd_, 'tg', range(20), KMT)
    print(nm_, 'KM maps:', sA, '\n      trainonly:', sB, '\n      open@arr corr %.2f' % np.corrcoef(np.nan_to_num(rA[:, 1]), np.nan_to_num(rB[:, 1]))[0, 1])
```