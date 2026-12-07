HYPOTHESIS: The target arm servo is delayed by 2 steps and about half as stiff. Its velocity signals are therefore about 0.7× the training size, the policy reads that as "arriving" and closes the gripper early, and its delayed fast feedback makes the joint and gripper commands oscillate. Together these spoil the approach and grasp.

The model fits are good enough to build the local loop model. The joint velocity and position step maps reach R² 0.94-0.997 in both environments. The acceleration map is good except for joints 1 and 3, where gravity and load effects make it noisy. The finger velocity model reaches R² ≥ 0.995 and the finger displacement model 0.84 (training) and 0.93 (target). The action coefficients again give the target/training response ratio: 0.45-0.55 for velocity and position and about 0.6 for acceleration, consistent with kp about halved. Now I'll assemble the closed-loop probe and validate it before using it on any edit. Starting from recorded pre-grasp states, it rolls the original policy forward 30 steps, using the fitted joint maps (delay 2 for the target, 0 for training), a local linear map from joint positions to the hand pose and carton-relative features (fitted on the same episode's nearby steps), and the fitted gripper model. The probe is credible if, with the original policy, the generated actions reproduce the recorded statistics of each environment: lag-1 to lag-6 action autocorrelations, the rate of a7 sign switching, and the finger-opening range. Specifically, a negative lag-1 pattern in the training env and a 6-9-step oscillation in the target.

```python
print('finger2 = -finger1 check:', np.abs(obs_tr[:,:,60]+obs_tr[:,:,61]).max(), np.abs(obs_tr[:,:,62]+obs_tr[:,:,63]).max())
FD = {}
c1, _, c2, _, _ = finger_fit(obs_tr, act_tr, 0, tr['phase_first_step'], 60); FD['tr'] = (c1, c2)
c1, _, c2, _, _ = finger_fit(obs_tg, act_tg, 2, tg['phase_first_step'], 20); FD['tg'] = (c1, c2)
KIN = list(range(49,60))     # eef_pos, eef_quat, eef_quat_site: functions of q[t]
LAG = list(range(0,7))       # milk_to_eef_pos/quat: functions of q[t-1]
def kin_map(obs, e, t0, pf):
    end = pf[e,1] if pf[e,1]>=0 else 500
    lo, hi = max(t0-25, 1), min(t0+25, end)
    Q = np.c_[np.ones(hi-lo), obs[e, lo:hi, jp]]; Qm = np.c_[np.ones(hi-lo), obs[e, lo-1:hi-1, jp]]
    lam = 1e-6*np.eye(8); lam[0,0]=0
    Lk = np.linalg.solve(Q.T@Q+lam, Q.T@obs[e, lo:hi][:, KIN]); Ll = np.linalg.solve(Qm.T@Qm+lam, Qm.T@obs[e, lo:hi][:, LAG])
    return Lk, Ll
def policy_x(Wd, o, xs_edit=None):
    x = normalize(o[None])[0]
    return np.clip(fwd_x(Wd, x[None])[0], -1, 1)
def probe(Wd, obs, act, pf, e, t0, env, K=30):
    JM = JM_tg if env=='tg' else JM_tr; d = 2 if env=='tg' else 0
    (p_df, q_df), (r1, s1, u1) = FD[env]
    Lk, Ll = kin_map(obs, e, t0, pf)
    o = obs[e, t0].copy(); q = o[jp].copy(); vel = o[OBS_FIELDS['joint_vel']].copy(); qprev = obs[e, t0-1, jp].copy()
    c = recon_c(act[e:e+1], d)[0, t0]; f1 = o[60]; dfp = obs[e,t0,60]-obs[e,t0-1,60]
    queue = [act[e, t0-k] for k in range(d, 0, -1)]   # pending recorded actions (oldest first)
    A = []
    for k in range(K):
        a = policy_x(Wd, o); A.append(a); queue.append(a); aa = queue.pop(0)
        vel_n = JM[:,0,0]*vel + JM[:,0,1]*aa[:7]; acc_n = JM[:,1,0]*vel + JM[:,1,1]*aa[:7]; q_n = q + JM[:,2,0]*vel + JM[:,2,1]*aa[:7]
        c = np.clip(c + 0.25*np.sign(aa[7]), -1, 1); tgt = 0.02*(1-c)
        df = p_df*dfp + q_df*(tgt - f1); f1n = np.clip(f1 + df, 0, 0.04); df = f1n - f1
        fv = r1*df + s1*dfp + u1*(tgt - f1n)
        qprev, q, vel, f1, dfp = q, q_n, vel_n, f1n, df
        o = o.copy(); o[jp] = q; o[OBS_FIELDS['joint_pos_cos']] = np.cos(q); o[OBS_FIELDS['joint_pos_sin']] = np.sin(q)
        o[OBS_FIELDS['joint_vel']] = vel; o[OBS_FIELDS['joint_acc']] = acc_n
        o[KIN] = np.r_[1, q] @ Lk; o[LAG] = np.r_[1, qprev] @ Ll
        o[60], o[61], o[62], o[63] = f1, -f1, fv, -fv
    return np.array(A)
def seq_stats(A_list):
    A = np.array(A_list)   # N,K,8
    d = A - A.mean(1, keepdims=True)
    ac = [((d[:,k:]*d[:,:-k]).sum((0,1))/(d*d).sum((0,1)))[:7].mean() for k in range(1,7)]
    sw7 = (np.sign(A[:,1:,7])*np.sign(A[:,:-1,7]) < 0).mean()
    return np.round(ac,2), round(sw7,2), np.abs(A[...,:7]).mean().round(2)
starts = [(e, t0) for e in range(20) for t0 in (20, 40, 60)]
def valid_starts(pf, obs):
    out=[]
    for e,t0 in starts:
        g = pf[e,1] if pf[e,1]>=0 else 500
        dd = np.linalg.norm(obs[e,t0,7:10]-obs[e,t0,49:52])
        if t0+30 < g and dd > 0.08: out.append((e,t0))
    return out
vs_tg = valid_starts(tg['phase_first_step'], obs_tg); vs_tr = valid_starts(tr['phase_first_step'], obs_tr)
print('n starts target', len(vs_tg), 'train', len(vs_tr))
P_tg = [probe(W, obs_tg, act_tg, tg['phase_first_step'], e, t0, 'tg') for e,t0 in vs_tg]
P_tr = [probe(W, obs_tr, act_tr, tr['phase_first_step'], e, t0, 'tr') for e,t0 in vs_tr]
R_tg = [act_tg[e, t0:t0+30] for e,t0 in vs_tg]; R_tr = [act_tr[e, t0:t0+30] for e,t0 in vs_tr]
print('acf lags1-6 (joint mean), a7 switch rate, mean|a|')
print(' recorded TRAIN ', seq_stats(R_tr)); print(' probe    TRAIN ', seq_stats(P_tr))
print(' recorded TARGET', seq_stats(R_tg)); print(' probe    TARGET', seq_stats(P_tg))
```