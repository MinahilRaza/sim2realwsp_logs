HYPOTHESIS: The target arm servo is delayed by 2 steps and about half as stiff. The policy reads its own motion as if the servo were stiff and immediate, so it misjudges "arrived" and its fast gripper and joint feedback lags. Calibrating the velocity reading (×1.4) fixes part of this; part comes from the delay itself.

The data-driven "training-equivalent reading" predictor is not usable. Its R² is only 0.2-0.8, and for the oscillating joints (0, 2, 4) it gives coefficients below 1 and negative acceleration weights. Those reflect the statistics of the original policy's target-environment oscillation, not the physics, so building it into the weights would encode the failure. I'll keep the physically derived factor instead. The servo step maps give a sustained-speed ratio of 0.161/0.117 = 1.37-1.39 rad/s per unit command, consistent with the observed 1.3-1.4 ratio of |joint_vel| at matched distances; ×1.4 is thus not a tuned value. Candidate A still leaves 7/20 narrow arrivals in the target-plant probe, so I need to see what the gripper does in those cases. I'll print per-episode arrival openings for the original and A in both plants. For the remaining narrow target cases under A, I'll trace a7 and the finger opening over the last 30 steps before arrival. If the fingers close through a sustained run of positive a7 (a decision to pre-close), the issue is the timing of the pre-shaping. A relay-like alternation would mean the delayed gripper loop is still oscillating, which calls for a delay-specific remedy on the gripper pathway.

```python
def arrival_trace(Wd, e, env, t0=10, K=160):
    JM = JM_tg if env=='tg' else JM_tr; d = 2 if env=='tg' else 0
    (p_df, q_df), (r1, s1, u1) = FD[env]; Lk, Ll = KM[e][0], KM[e][1]
    so, sa = (obs_tg, act_tg) if env=='tg' else (obs_tr, act_tr)
    o = so[e, t0].copy(); q = o[jp].copy(); vel = o[OBS_FIELDS['joint_vel']].copy(); qprev = so[e, t0-1, jp].copy()
    c = recon_c(sa[e:e+1], d)[0, t0]; f1 = o[60]; dfp = so[e,t0,60]-so[e,t0-1,60]
    queue = [sa[e, t0-k] for k in range(d, 0, -1)]
    feat = lambda qq: np.r_[1, qq, np.cos(qq), np.sin(qq)]
    tr_ = []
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
        rel = o[49:52]-o[7:10]
        tr_.append((t0+k, a[7], 2*f1*1000, rel[2]*100, np.linalg.norm(rel[:2])*100, np.linalg.norm(vel)))
        if rel[2] < 0.09 and np.linalg.norm(rel[:2]) < 0.04: break
    return np.array(tr_)
rA_tg, rA_tr = summ['A: vel x1.4']; r0_tg, r0_tr = summ['orig']
print('opening at arrival  target-plant orig:', r0_tg[:,1].round(0)); print('                   target-plant A   :', rA_tg[:,1].round(0))
print('                   train-plant orig :', r0_tr[:,1].round(0)); print('                   train-plant A    :', rA_tr[:,1].round(0))
narrow = [e for e in range(20) if rA_tg[e,1] < 60]; print('narrow under A (target plant):', narrow)
for e in narrow[:3]:
    T = arrival_trace(cands['A: vel x1.4'], e, 'tg')
    print(f'ep {e} last 30 steps: step, a7, opening, rel z cm, lateral cm, |vel|'); print(T[-30::2].round(2))
```