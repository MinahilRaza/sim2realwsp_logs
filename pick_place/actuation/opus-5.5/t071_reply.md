HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo that responds about half as strongly per step. This miscalibrates the policy's joint_vel cues and delays its finger-feedback brake. The final descent is also halved because the main descent joint (joint 1) slows more (0.62×) than the opposing lifting joint 3 (0.76×), so the gripper closes before the fingertips reach the carton.

The decomposition explains the slow descent: it is the difference of joint 1 lowering the hand (−0.448 → −0.277 cm/step) and joints 3/5 raising it (+0.22 → +0.165). That also explains why output gain cannot help. Joint 1 is saturated, so scaling outputs would only speed up the lifting joints and slow the net descent further. The descent cannot be restored by weights in a principled way, so the gripper decision has to wait longer. With vel ×1.4 + finger predictor, 53/100 first closures in the target-plant probe are still above the carton. I need to know whether those come from sustained closing decisions (the policy believes it is at grasp height) or from short pulses amplified by the delay. I will trace three "high" cases under the candidate: a7, opening, rel z, lateral, |vel| over the last 20 steps before closure. Sustained a7 > 0 for many steps would mean the height reading is what triggers closure. Short pulses would mean the delay overshoot is still the cause.

```python
def closure_trace(Wd, e, JM, d, fdkey, maps, t0=10, K=260):
    (p_df, q_df), (r1, s1, u1) = FD[fdkey]; Lk, Ll = maps
    so, sa = obs_tr, act_tr
    o = so[e, t0].copy(); q = o[jp].copy(); vel = o[OBS_FIELDS['joint_vel']].copy(); qprev = so[e, t0-1, jp].copy()
    c = recon_c(sa[e:e+1], d)[0, t0]; f1 = o[60]; dfp = so[e, t0, 60] - so[e, t0-1, 60]
    queue = [sa[e, t0-k] for k in range(d, 0, -1)]
    feat = lambda qq: np.r_[1, qq, np.cos(qq), np.sin(qq)]
    rows = []; peaked = False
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
        if 2*f1*1000 > 70: peaked = True
        if peaked and 2*f1*1000 < 50 and np.linalg.norm(rel[:2])*100 < 4: break
    return np.array(rows)
Rq = CL[('vel1.4+QP', 'target')]
highs = [e for e in range(100) if Rq[e][0] == 'high']
print('high-closure eps (QP):', highs[:20])
for e in highs[:3]:
    print('ep', e, ' step a7 open relz lat |vel|'); print(np.round(closure_trace(QP, e, JM_tg, 2, 'tg', MAPS100[e])[-20:], 2))
```