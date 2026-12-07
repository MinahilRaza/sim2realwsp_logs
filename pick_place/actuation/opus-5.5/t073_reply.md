HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo that responds about half as strongly per step. This miscalibrates the policy's joint_vel "keep open while moving" cue and destabilises its delayed gripper hover loop, so the fingers are often narrower than the carton as the hand descends past the carton top.

vel ×1.4 + finger predictor is the best candidate on every varied plant: good first closures 42/72/43/52 (target stiffness at delays 2/1/3, half-way stiffness), against 3/6/4/21 for orig. The predictor alone does almost nothing, but it adds 8–15 points on top of the velocity rescale, so the two parts act together. Smaller rescales (×1.2) give less. However, "first closure below 50 mm" is overly pessimistic, because a dip at rel z 10–12 cm happens 2–4 cm above the carton top and is usually reopened before the fingers reach it. The physically relevant event is the fingers passing the carton top (rel z ≈ 8 → 6.5 cm). I will switch to a crossing probe: run until the grip site is 6.5 cm above the carton centre and record the minimum opening while rel z is in [6.5, 8.5] cm and the lateral offset on entry. Outcomes are clean (≥ 55 mm and < 2.5 cm), narrow, offset, or stall (never descends). If vel ×1.4 + QP keeps a clear lead here and stalls stay rare, I will save it as the edit.

```python
def crossing_probe(Wd, e, JM, d, fdkey, maps, t0=10, K=320):
    (p_df, q_df), (r1, s1, u1) = FD[fdkey]; Lk, Ll = maps
    so, sa = obs_tr, act_tr
    o = so[e, t0].copy(); q = o[jp].copy(); vel = o[OBS_FIELDS['joint_vel']].copy(); qprev = so[e, t0-1, jp].copy()
    c = recon_c(sa[e:e+1], d)[0, t0]; f1 = o[60]; dfp = so[e, t0, 60] - so[e, t0-1, 60]
    queue = [sa[e, t0-k] for k in range(d, 0, -1)]
    feat = lambda qq: np.r_[1, qq, np.cos(qq), np.sin(qq)]
    mins = []; lat_in = None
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
        rel = o[49:52] - o[7:10]; relz = rel[2]*100; lat = np.linalg.norm(rel[:2])*100
        if relz < 8.5 and lat < 4:
            if lat_in is None: lat_in = lat
            mins.append(2*f1*1000)
        if relz < 6.5 and lat < 4:
            m_ = min(mins)
            cls = 'offset' if lat_in >= 2.5 else ('narrow' if m_ < 55 else 'clean')
            return cls, t0+k+1, m_, lat_in
    return 'stall', -1, np.nan, np.nan
def crossing_summary(Wd, JM, d, fdkey):
    R_ = [crossing_probe(Wd, e, JM, d, fdkey, MAPS100[e]) for e in range(100)]
    cnt = {c_: sum(r_[0] == c_ for r_ in R_) for c_ in ['clean', 'narrow', 'offset', 'stall']}
    st = [r_[1] for r_ in R_ if r_[0] != 'stall']
    return cnt, (np.median(st) if st else np.nan), R_
plants_x = OrderedDict([('tg d2', (JM_tg, 2, 'tg')), ('tg d1', (JM_tg, 1, 'tg')), ('tg d3', (JM_tg, 3, 'tg')), ('mid d2', (JM_mid, 2, 'tg')), ('train', (JM_tr, 0, 'tr'))])
C7 = OrderedDict([('orig', W), ('vel1.2+QP', add_qpos_predictor(make_edit({'joint_vel': 1.2}), 0.1)), ('vel1.4', V14), ('vel1.4+QP', QP),
                  ('vel1.6+QP', add_qpos_predictor(make_edit({'joint_vel': 1.6}), 0.1)), ('b7 -0.3', with_b7(W, -0.3))])
print('cell = clean/narrow/offset/stall crossing of carton top (of 100), median step')
print('%-11s' % '' + ''.join('%-22s' % p for p in plants_x))
XS = {}
for k, Wd_ in C7.items():
    cells = []
    for pn_, pl in plants_x.items():
        cnt, ms, R_ = crossing_summary(Wd_, *pl); XS[(k, pn_)] = R_
        cells.append('%2d/%2d/%2d/%2d  %4.0f' % (cnt['clean'], cnt['narrow'], cnt['offset'], cnt['stall'], ms))
    print('%-11s' % k + ''.join('%-22s' % c_ for c_ in cells))
```