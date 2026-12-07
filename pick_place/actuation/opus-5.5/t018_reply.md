HYPOTHESIS: The target environment applies each joint command 2 control steps late, and either the joint stiffness is lower (kp about halved, still critically damped) or the delayed command is an absolute goal computed from the stale joint position. Either way, the arm responds later and more weakly than the policy expects, which slows the phases and destabilises the policy's fast self-feedback near the carton.

The physical fits confirm a clean 2-step delay. Pure lag 2 fits best for every joint (R² 0.98-0.997), better than lag 1, lag 3 or a mix of lags 2 and 3, and training fits lag 0 with kp ≈ 50 (except joint 1, which gravity distorts). But at lag 2 the target stiffness comes out at about 0.4-0.5 of training (kp 18-24, ζ ≈ 1). How the delay is implemented matters for the fix. A queued relative action (goal = current q + 0.05·a[t-2]) with a genuinely softer controller is one explanation. A stale goal (goal = q[t-2] + 0.05·a[t-2], computed when the action was issued) is another: it would also appear as "less response" while the arm moves, with kp unchanged. I'll fit both models per joint with kp and kd free, comparing residuals and the fitted gains. If the stale-goal model gives kp ≈ 50 with an equal or better fit, the stiffness is unchanged and only the timing differs. If the relative-delay model wins with kp ≈ 25, the arm really is about half as stiff.

```python
def fit_models(obs, act, steps=slice(10,490)):
    q = obs[:,:,jp]; qd = obs[:,:,OBS_FIELDS['joint_vel']]; idx = np.arange(steps.start, steps.stop)
    out=[]
    for j in range(7):
        dq = q[:, idx+1, j]-q[:, idx, j]; qd1 = qd[:, idx+1, j]; qd0 = qd[:, idx, j]
        a2 = np.clip(act[:, idx-2, j],-1,1)
        row=[]
        for model in ['M1','M2']:
            if model=='M1': e0 = -0.05*a2                    # q0 - goal
            else: e0 = (q[:, idx, j] - q[:, idx-2, j]) - 0.05*a2
            def r(p):
                E = expm(np.array([[0,1],[-p[0],-p[1]]])*0.05)
                pq = (E[0,0]-1)*e0 + E[0,1]*qd0; pv = E[1,0]*e0 + E[1,1]*qd0
                return np.concatenate([(pq-dq).ravel()*20, (pv-qd1).ravel()])
            sol = least_squares(r, [40,12], bounds=([1,0.1],[500,100])); rr = r(sol.x); n=rr.size//2
            row += [sol.x[0], sol.x[1], 1-(rr[:n]/20).var()/dq.var(), 1-rr[n:].var()/qd1.var()]
        out.append(row)
    return np.array(out)
fm = fit_models(obs_tg, act_tg)
print('TARGET  M1 (relative, delayed): kp kd R2dq R2qd | M2 (stale goal): kp kd R2dq R2qd')
print(fm.round(3))
```