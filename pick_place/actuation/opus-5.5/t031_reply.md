HYPOTHESIS: The target arm servo is delayed by 2 steps and about half as stiff. Its velocity signals are therefore about 0.7× the training size, the policy reads that as "arriving" and closes the gripper early, and its delayed fast feedback makes the joint and gripper commands oscillate. Together these spoil the approach and grasp.

The loop probe reproduces the recorded target behaviour closely from 59 pre-grasp start states with the original policy. Joint action autocorrelations at lags 1-6 are 0.53, 0.23, 0.02, -0.10, -0.16, -0.19 against recorded 0.56, 0.27, 0.06, -0.10, -0.14, -0.14. The a7 sign-switch rate is 0.16 vs 0.15, and mean |a| is 0.81 vs 0.80. So the fitted plant model (2-step delay, softer servo, gripper integrator, local kinematics) captures the target's fast closed-loop dynamics. The training-env statistics came out as NaN because one joint's action was constant in some windows (zero variance). I'll fix the statistic (skip zero-variance channels) and re-run the training validation. I'll also add two outcome-relevant metrics that I can compare with the recorded data in both environments: the finger-opening range (min and mean) over the 30 steps, and the hand displacement toward the carton over the 30 steps. If the training-env probe also matches its recorded statistics (mostly positive short-lag correlation, a7 switch rate about 0.07-0.09, fingers staying open), I can use the probe to compare candidate edits in both environments.

```python
def seq_stats(A_list, F_list=None):
    A = np.array(A_list); d = A - A.mean(1, keepdims=True); den = (d*d).sum((0,1))
    ok = den[:7] > 1e-6
    ac = [np.mean(((d[:,k:]*d[:,:-k]).sum((0,1))[:7][ok]/den[:7][ok])) for k in range(1,7)]
    sw7 = (np.sign(A[:,1:,7])*np.sign(A[:,:-1,7]) < 0).mean()
    return np.round(ac,2), round(sw7,3), round(float(np.abs(A[...,:7]).mean()),2), round(float((A[...,7]>0).mean()),3)
def probe_full(Wd, obs, act, pf, e, t0, env, K=30):
    # same as probe but also returns finger opening and hand distance to carton
    JM = JM_tg if env=='tg' else JM_tr; d = 2 if env=='tg' else 0
    (p_df, q_df), (r1, s1, u1) = FD[env]
    Lk, Ll = kin_map(obs, e, t0, pf)
    o = obs[e, t0].copy(); q = o[jp].copy(); vel = o[OBS_FIELDS['joint_vel']].copy(); qprev = obs[e, t0-1, jp].copy()
    c = recon_c(act[e:e+1], d)[0, t0]; f1 = o[60]; dfp = obs[e,t0,60]-obs[e,t0-1,60]
    queue = [act[e, t0-k] for k in range(d, 0, -1)]
    A=[]; F=[]; D=[]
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
        F.append(2*f1); D.append(np.linalg.norm(o[49:52]-o[7:10]))
    return np.array(A), np.array(F), np.array(D)
def run_probe(Wd, env_data, env):
    obs, act, pf, vs = env_data
    res = [probe_full(Wd, obs, act, pf, e, t0, env) for e,t0 in vs]
    A = [r[0] for r in res]; F = np.array([r[1] for r in res]); D = np.array([r[2] for r in res])
    d0 = np.array([np.linalg.norm(obs[e,t0,49:52]-obs[e,t0,7:10]) for e,t0 in vs])
    return seq_stats(A), round(float(F.min(1).mean()*1000),1), round(float(F.mean()*1000),1), round(float((d0 - D[:,-1]).mean()*100),2)
TGD = (obs_tg, act_tg, tg['phase_first_step'], vs_tg); TRD = (obs_tr, act_tr, tr['phase_first_step'], vs_tr)
def rec_stats(obs, act, vs):
    A = [act[e,t0:t0+30] for e,t0 in vs]; F = np.array([(obs[e,t0+1:t0+31,60]-obs[e,t0+1:t0+31,61]) for e,t0 in vs])
    D = np.array([np.linalg.norm(obs[e,t0+30,49:52]-obs[e,t0+30,7:10]) for e,t0 in vs]); d0 = np.array([np.linalg.norm(obs[e,t0,49:52]-obs[e,t0,7:10]) for e,t0 in vs])
    return seq_stats(A), round(float(F.min(1).mean()*1000),1), round(float(F.mean()*1000),1), round(float((d0-D).mean()*100),2)
print('[acf1-6, a7 switch, mean|a|, frac a7>0], min opening mm, mean opening mm, approach progress cm in 30 steps')
print('recorded TRAIN ', rec_stats(obs_tr, act_tr, vs_tr)); print('probe    TRAIN ', run_probe(W, TRD, 'tr'))
print('recorded TARGET', rec_stats(obs_tg, act_tg, vs_tg)); print('probe    TARGET', run_probe(W, TGD, 'tg'))
print('probe: train-start states in TARGET plant', run_probe(W, TRD, 'tg'))
```