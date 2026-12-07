HYPOTHESIS: The target environment differs in two ways: actions are delayed by 2 control steps, and the joint impedance stiffness is about halved (kp ≈ 25 instead of 50, still critically damped). The arm therefore responds half as strongly and 100 ms late, which slows every phase and destabilises the policy's fast self-feedback, causing gripper and arm oscillation near the carton.

The physical one-step model gives a clean picture. In training (d = 0, R² 0.99) the coefficients match the stated controller analytically: for kp = 50 critically damped over 0.05 s, the predicted values are Δq←a 0.0025, qd←a 0.088, qd←qd 0.45 and Δq←qd 0.035, against measured 0.0025, 0.086, 0.43 and 0.034. In the target the best model is d = 2 (R² 0.996 / 0.988), but its coefficients are 0.0013, 0.046, 0.59 and 0.0385. Those match kp = 25 critically damped almost exactly (predicted 0.0013, 0.049, 0.58, 0.039). A smaller action scale alone would not change qd←qd, so the stiffness itself appears to differ. Now I'll check this properly. For each joint I'll compute the exact step map from the matrix exponential of [[0,1],[-kp,-kd]] over 0.05 s, fit kp and kd to the measured coefficients for each lag d, and also test a fractional delay (a mix of a[t-2] and a[t-3]). The gripper fits were weak at every lag, so I'll look at the gripper separately later. If all joints give kp ≈ 25 and kd ≈ 10 at a clean d = 2, then the target has a 2-step delay plus a halved arm stiffness.

```python
from scipy.linalg import expm
from scipy.optimize import least_squares
def step_map(kp, kd, T=0.05):
    A = np.array([[0,1],[-kp,-kd]]); 
    # state s=(q - goal, qd); goal fixed during step; s(T) = expm(A T) s(0)
    E = expm(A*T)
    # q(T)-q0 = (E[0,0]-1)*(q0-goal) + E[0,1]*qd0 ; q0-goal = -0.05a
    return {'dq_qd':E[0,1], 'dq_a':-(E[0,0]-1)*0.05, 'qd_qd':E[1,1], 'qd_a':-E[1,0]*0.05}
print('kp50 crit', {k:round(v,4) for k,v in step_map(50, 2*np.sqrt(50)).items()})
print('kp25 crit', {k:round(v,4) for k,v in step_map(25, 2*np.sqrt(25)).items()})
def fit_kpkd(obs, act, d, wmix=None, steps=slice(10,490)):
    q = obs[:,:,jp]; qd = obs[:,:,OBS_FIELDS['joint_vel']]; idx = np.arange(steps.start, steps.stop)
    res=[]
    for j in range(7):
        a = np.clip(act[:, idx-d, j],-1,1)
        if wmix is not None: a = wmix*a + (1-wmix)*np.clip(act[:, idx-d-1, j],-1,1)
        dq = q[:, idx+1, j]-q[:, idx, j]; qd1 = qd[:, idx+1, j]; qd0 = qd[:, idx, j]
        def r(p):
            m = step_map(*p)
            return np.concatenate([((m['dq_qd']*qd0+m['dq_a']*a)-dq).ravel()*20, ((m['qd_qd']*qd0+m['qd_a']*a)-qd1).ravel()])
        sol = least_squares(r, [40, 12], bounds=([1,0.1],[500,100]))
        rr = r(sol.x); n = rr.size//2
        r2q = 1 - (rr[:n]/20).var()/dq.var(); r2v = 1 - rr[n:].var()/qd1.var()
        res.append([sol.x[0], sol.x[1], sol.x[1]/(2*np.sqrt(sol.x[0])), r2q, r2v])
    return np.array(res)
print('TRAIN d=0 [kp, kd, zeta, R2dq, R2qd]\n', fit_kpkd(obs_tr[:20], act_tr[:20], 0).round(3))
for d in [1,2,3]:
    print('TARGET d=%d\n'%d, fit_kpkd(obs_tg, act_tg, d).round(3))
for w in [0.75, 0.5]:
    print('TARGET mix w*a[t-2]+(1-w)*a[t-3], w=%.2f\n'%w, fit_kpkd(obs_tg, act_tg, 2, w).round(3))
```