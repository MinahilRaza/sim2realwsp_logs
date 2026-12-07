HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo that responds about half as strongly per step (steady-state speed ~0.72×). This miscalibrates the policy's joint_vel cues (keep the gripper open while travelling, arm damping), and with the delay its tentative closing pulses become near-full closes that push or topple the carton. Carry and release are only mildly affected.

The release analysis shows carry is not a systematic failure route. Target releases happen at slightly larger x (median 0.079 vs 0.053), with x speed at release 0.72× of train, the same steady-state ratio as the joints. Only ep 13 released outside the compartment (x = 0.153); every other lifted target episode landed inside. So the fix should target the approach/grasp stage, where joint_vel recalibration is the effective lever. The choice is between ×1.4 (steady-state ratio), ×1.9 (per-step ratio) or in between, with or without the finger-position predictor. To pick on robustness rather than the nominal model alone, I will run the 100-state arrival probe on varied plants: target stiffness with delay 1, 2 or 3 steps, train stiffness with delay 2, and the pure train plant. A candidate that helps across all delayed plants and does not break the stiffer ones is preferred, even if another is marginally better on the nominal target plant.

```python
def arrival_probe3(Wd, e, JM, d, fdkey, maps, t0=10, K=200):
    (p_df, q_df), (r1, s1, u1) = FD[fdkey]; Lk, Ll = maps
    so, sa = obs_tr, act_tr
    o = so[e, t0].copy(); q = o[jp].copy(); vel = o[OBS_FIELDS['joint_vel']].copy(); qprev = so[e, t0-1, jp].copy()
    c = recon_c(sa[e:e+1], d)[0, t0]; f1 = o[60]; dfp = so[e, t0, 60] - so[e, t0-1, 60]
    queue = [sa[e, t0-k] for k in range(d, 0, -1)]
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
MAPS100 = {e: (KM[e][:2] if e < 20 else KMT[e]) for e in range(100)}
def plant_summary(Wd, JM, d, fdkey):
    r_ = np.array([arrival_probe3(Wd, e, JM, d, fdkey, MAPS100[e]) for e in range(100)]); ok = r_[:, 0] >= 0
    return '%3d %3d %3d %3d' % (ok.sum(), (r_[ok, 1] < 55).sum(), (r_[ok, 3] < 50).sum(), (r_[ok, 2] > 3).sum())
plants = OrderedDict([('tgK d2 (target)', (JM_tg, 2, 'tg')), ('tgK d1', (JM_tg, 1, 'tg')), ('tgK d3', (JM_tg, 3, 'tg')),
                      ('trK d2', (JM_tr, 2, 'tg')), ('trK d0 (train)', (JM_tr, 0, 'tr'))])
C4 = OrderedDict([('orig', W), ('vel1.4', V14), ('vel1.4+QP', QP), ('vel1.6', make_edit({'joint_vel': 1.6})), ('vel1.9', make_edit({'joint_vel': 1.9}))])
print('cell = arrived, narrow<55, min10<50, lat>3   (of 100 initial states)')
print('%-12s' % '' + ''.join('%-20s' % p for p in plants))
for k, Wd_ in C4.items():
    print('%-12s' % k + ''.join('%-20s' % plant_summary(Wd_, *pl) for pl in plants.values()))
```