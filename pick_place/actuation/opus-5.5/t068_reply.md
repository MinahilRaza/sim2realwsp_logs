HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo that responds about half as strongly per step (steady-state speed ~0.72×). This miscalibrates the policy's joint_vel cues (keep the gripper open while travelling, arm damping), and the finger-feedback brake reacts too late through the delay, so tentative closing pulses become near-full closes that push or topple the carton.

The unit analysis partly supports the recalibration story. The a7-relevant layer-1 units (124, 49, 206, 222, 241, 194) sit away from their train-level activations in target closing-window states, and the edit moves most of them back (mean gap 0.268 → 0.202). However, it overshoots several: mean a7 in those states goes from −0.18 to −0.79, well below train's −0.17. That raises a real risk my arrival probe cannot see: the edited policy might suppress closing so strongly that it fails to close at grasp height. I will extend the closed-loop probe past arrival to the first full closure (opening < 50 mm) and classify each of the 100 initial states. Good means rel z < 7.5 cm and lateral < 2.5 cm; the other classes are closed high (rel z ≥ 7.5), closed off-centre, or never closed within 250 steps. This covers orig and the candidates on the target and train plants. If the edit raises good closures without many never-closed cases, it is safe. A jump in never-closed cases would show over-suppression and argue for a smaller scale.

```python
def closure_probe(Wd, e, JM, d, fdkey, maps, t0=10, K=260):
    (p_df, q_df), (r1, s1, u1) = FD[fdkey]; Lk, Ll = maps
    so, sa = obs_tr, act_tr
    o = so[e, t0].copy(); q = o[jp].copy(); vel = o[OBS_FIELDS['joint_vel']].copy(); qprev = so[e, t0-1, jp].copy()
    c = recon_c(sa[e:e+1], d)[0, t0]; f1 = o[60]; dfp = so[e, t0, 60] - so[e, t0-1, 60]
    queue = [sa[e, t0-k] for k in range(d, 0, -1)]
    feat = lambda qq: np.r_[1, qq, np.cos(qq), np.sin(qq)]
    peaked = False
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
        if 2*f1*1000 > 70: peaked = True
        if peaked and 2*f1*1000 < 50 and lat < 4.0:
            cls = 'good' if (relz < 7.5 and lat < 2.5) else ('high' if relz >= 7.5 else 'offset')
            return cls, t0+k+1, relz, lat
    return 'none', -1, np.nan, np.nan
def closure_summary(Wd, JM, d, fdkey):
    R_ = [closure_probe(Wd, e, JM, d, fdkey, MAPS100[e]) for e in range(100)]
    cnt = {c_: sum(r_[0] == c_ for r_ in R_) for c_ in ['good', 'high', 'offset', 'none']}
    steps = [r_[1] for r_ in R_ if r_[0] == 'good']
    return cnt, (np.median(steps) if steps else np.nan), R_
CL = {}
for k, Wd_ in [('orig', W), ('vel1.4', V14), ('vel1.4+QP', QP), ('vel1.6', make_edit({'joint_vel': 1.6})), ('vel1.9', make_edit({'joint_vel': 1.9}))]:
    for pk_, pl in [('target', plants['tgK d2 (target)']), ('train', plants['trK d0 (train)'])]:
        cnt, ms, R_ = closure_summary(Wd_, *pl); CL[(k, pk_)] = R_
        print('%-10s %-6s %s  median good-closure step %.0f' % (k, pk_, cnt, ms))
```