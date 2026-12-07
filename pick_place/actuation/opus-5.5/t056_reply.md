HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo that responds about half as strongly per step. The policy's joint_vel readings (arm feedback and its "still travelling → keep the gripper open" cue) are therefore miscalibrated. With the delay, each tentative closing pulse, which in train is cut short after 1–2 steps by finger-motion feedback, now runs about 2d+1 = 5 steps and nearly closes the gripper above the carton.

The 80 unseen initial states confirm the recalibration generalises in the target-plant probe. Narrow arrivals fall from 48/79 (orig) to 25/80 (×1.4), 15/80 (×1.7) and 12/76 (×1.9), with 4 non-arrivals at ×1.9. The probe is pessimistic in absolute terms (orig 61% narrow vs 35% recorded topples), so only the relative change counts. There is a trade-off: median lateral offset at arrival is best at ×1.4 (1.6 cm) and worse at ×1.7/×1.9 (2.9/3.7 cm). That suggests the velocity reading serves arm control and the gripper cue at different effective scales (steady-state ratio 0.72 vs per-step ratio 0.52). To see what the remaining failures look like, I will trace the probe for a few narrow cases under ×1.4 and ×1.7: a7, opening, rel z, lateral, |vel|. If the narrow cases are short pulses that overshoot to 45 mm (the delay mechanism), the next lever is a delay-aware gripper brake. If they are sustained closes while the hand stalls above the carton, the arm-control side is the problem.

```python
def probe_trace(Wd, e, env, maps, t0=10, K=200):
    JM = JM_tg if env == 'tg' else JM_tr; d = 2 if env == 'tg' else 0
    (p_df, q_df), (r1, s1, u1) = FD[env]; Lk, Ll = maps
    so, sa = obs_tr, act_tr
    o = so[e, t0].copy(); q = o[jp].copy(); vel = o[OBS_FIELDS['joint_vel']].copy(); qprev = so[e, t0-1, jp].copy()
    c = recon_c(sa[e:e+1], d)[0, t0]; f1 = o[60]; dfp = so[e, t0, 60] - so[e, t0-1, 60]
    queue = [sa[e, t0-k] for k in range(d, 0, -1)]
    feat = lambda qq: np.r_[1, qq, np.cos(qq), np.sin(qq)]
    rows = []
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
        rel = o[49:52] - o[7:10]
        rows.append([t0+k+1, a[7], 2*f1*1000, rel[2]*100, np.linalg.norm(rel[:2])*100, np.linalg.norm(vel)])
        if rel[2] < 0.09 and np.linalg.norm(rel[:2]) < 0.04: break
    return np.array(rows)
r14 = R100['vel1.4']; idx_n = [20 + i for i in np.where(r14[:, 1] < 55)[0]][:25]
print('narrow under vel1.4 (ep ids):', idx_n)
for e in idx_n[:3]:
    tr_ = probe_trace(make_edit({'joint_vel': 1.4}), e, 'tg', KMT[e])
    print('ep', e, 'vel1.4 last 16 steps: step a7 open relz lat |vel|'); print(np.round(tr_[-16:], 2))
r17 = R100['vel1.7']; idx_n7 = [20 + i for i in np.where(r17[:, 1] < 55)[0]]
print('narrow under vel1.7:', idx_n7)
e = idx_n7[0]; tr_ = probe_trace(make_edit({'joint_vel': 1.7}), e, 'tg', KMT[e])
print('ep', e, 'vel1.7 last 16'); print(np.round(tr_[-16:], 2))
```