HYPOTHESIS: The target arm servo is delayed by 2 steps and about half as stiff. The policy reads the smaller joint velocities as "arrived", so the gripper closes early, and the delayed feedback makes the gripper oscillate. The fingers therefore reach the carton top too narrow: recorded arrival openings in the target are often 4-62 mm, against mostly 64-80 mm in training.

The recorded arrivals confirm the mechanism at the decisive moment. When the grip site first comes within 9 cm above the carton centre and within 4 cm laterally, the training fingers are open 52-80 mm (median about 77). In the target, 9 of 20 episodes arrive with 4-62 mm, and those include the topple and no-grasp episodes 2, 9, 15 and 16, among others. The target also arrives later (step 48-129 vs 36-84). The global kinematic map is accurate: hand position error ≤ 2.7 mm, carton-relative error mostly ≤ 1 cm. So I can now roll the loop probe from step 10 to the arrival and compare edits on the decisive quantities: opening at arrival, lateral offset and arrival time. First I'll validate the arrival probe with the original policy in both plants against the recorded arrivals above, then evaluate candidates A (vel ×1.4) and A2 (vel ×1.4, acc ×1.6). If the probe reproduces "training wide open, target often narrow" for the original policy, and A restores wide openings in the target plant without delaying arrival much, A is supported at the stage that decides the grasp.

```python
def arrival_probe(Wd, e, env, src_obs, src_act, t0=10, K=160):
    JM = JM_tg if env=='tg' else JM_tr; d = 2 if env=='tg' else 0
    (p_df, q_df), (r1, s1, u1) = FD[env]; Lk, Ll = KM[e][0], KM[e][1]
    o = src_obs[e, t0].copy(); q = o[jp].copy(); vel = o[OBS_FIELDS['joint_vel']].copy(); qprev = src_obs[e, t0-1, jp].copy()
    c = recon_c(src_act[e:e+1], d)[0, t0]; f1 = o[60]; dfp = src_obs[e,t0,60]-src_obs[e,t0-1,60]
    queue = [src_act[e, t0-k] for k in range(d, 0, -1)]
    feat = lambda qq: np.r_[1, qq, np.cos(qq), np.sin(qq)]
    opens=[]
    for k in range(K):
        a = policy_x(Wd, o); queue.append(a); aa = queue.pop(0)
        vel_n = JM[:,0,0]*vel + JM[:,0,1]*aa[:7]; acc_n = JM[:,1,0]*vel + JM[:,1,1]*aa[:7]; q_n = q + JM[:,2,0]*vel + JM[:,2,1]*aa[:7]
        c = np.clip(c + 0.25*np.sign(aa[7]), -1, 1); tgt = 0.02*(1-c)
        df = p_df*dfp + q_df*(tgt - f1); f1n = np.clip(f1 + df, 0, 0.04); df = f1n - f1
        fv = r1*df + s1*dfp + u1*(tgt - f1n)
        qprev, q, vel, f1, dfp = q, q_n, vel_n, f1n, df
        o = o.copy(); o[jp] = q; o[OBS_FIELDS['joint_pos_cos']] = np.cos(q); o[OBS_FIELDS['joint_pos_sin']] = np.sin(q)
        o[OBS_FIELDS['joint_vel']] = vel; o[OBS_FIELDS['joint_acc']] = acc_n
        o[KIN] = feat(q) @ Lk; o[LAG] = feat(qprev) @ Ll
        o[60], o[61], o[62], o[63] = f1, -f1, fv, -fv
        opens.append(2*f1)
        rel = o[49:52]-o[7:10]
        if rel[2] < 0.09 and np.linalg.norm(rel[:2]) < 0.04:
            return t0+k+1, 2*f1*1000, np.linalg.norm(rel[:2])*100, min(opens[-10:])*1000
    return -1, np.nan, np.nan, np.nan
def arrival_summary(Wd, env, src='own'):
    res=[]
    for e in range(20):
        so, sa = (obs_tg, act_tg) if (src=='tg' or (src=='own' and env=='tg')) else (obs_tr, act_tr)
        res.append(arrival_probe(Wd, e, env, so, sa))
    r = np.array(res)
    ok = r[:,0] >= 0
    return r, dict(arrived=int(ok.sum()), med_step=float(np.median(r[ok,0])), open_med=float(np.nanmedian(r[:,1])), open_lt60=int((r[ok,1]<60).sum()), minopen10_lt55=int((r[ok,3]<55).sum()), lat_med=float(np.nanmedian(r[:,2])))
r_tr0, s_tr0 = arrival_summary(W, 'tr'); r_tg0, s_tg0 = arrival_summary(W, 'tg')
print('recorded TRAIN: open<60:', int((ar_tr[:,2]<60).sum()), 'median open', np.nanmedian(ar_tr[:,2]).round(1), 'median step', np.median(ar_tr[:,1]))
print('recorded TARGET: open<60:', int((ar_tg[:,2]<60).sum()), 'median open', np.nanmedian(ar_tg[:,2]).round(1), 'median step', np.median(ar_tg[:,1]))
print('probe orig TRAIN plant ', s_tr0); print('probe orig TARGET plant', s_tg0)
print('per-episode probe target opening at arrival:', r_tg0[:,1].round(0))
print('per-episode probe train  opening at arrival:', r_tr0[:,1].round(0))
```