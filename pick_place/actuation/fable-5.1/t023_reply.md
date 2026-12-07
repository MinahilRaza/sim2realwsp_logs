HYPOTHESIS: the policy closes the gripper when it perceives low joint velocities (its "arrived" cue) and uses velocity feedback for the arm; the target arm's velocity response is only ≈0.62× of training for the same commands (2-step dead time, half stiffness), so the cue fires too early and the coordination breaks.

The acceleration field is a scaled backward difference (acc[t] ≈ 0.689·(v[t]−v[t−1])/dt, R² 0.996) and the relative quaternion model is exact, so only the finger model remains imprecise (R² 0.77, contaminated by contact). I will refit the finger velocity model on contact-free steps (before the first grasp, away from the joint limits) with a second-order structure and verify it against the recorded step response (0 → −0.02 → −0.041 → −0.053 → −0.058 → −0.064 → −0.067 m/s); then I assemble the surrogate closed-loop model and validate it by rolling the ORIGINAL policy from the recorded initial states in the training-plant model and in the target-plant model, comparing with the recorded approach trajectories (eef path, time and height of the sustained close command).

```python
X=[];Y=[]
for e in range(100):
    tg_ = tr['phase_first_step'][e,1]; T = tg_ if tg_>0 else 500
    for t in range(3,min(T,499)):
        f=G[e,t,0]
        if 0.003<f<0.0385 and 0.003<G[e,t+1,0]<0.0385:
            X.append([G[e,t,2], G[e,t-1,2], np.sign(A7[e,t]), np.sign(A7[e,t-1])]); Y.append(G[e,t+1,2])
X=np.array(X);Y=np.array(Y); cf,_,_,_=lstsq(X,Y,rcond=None); print('free-space fvel model [fvel, fvel-1, sgn a, sgn a-1]:', np.round(cf,4), 'R2', round(1-((X@cf-Y)**2).mean()/Y.var(),3), 'n', len(Y))
def sim_finger(cf, cmds, f0=0.04):
    f=f0; v=0; vprev=0; fs=[f]; vs=[v]
    for t in range(len(cmds)):
        vn = cf[0]*v + cf[1]*vprev + cf[2]*np.sign(cmds[t]) + (cf[3]*np.sign(cmds[t-1]) if t>0 else cf[3]*np.sign(cmds[0]))
        fn = f + 0.05*vn
        if fn<0: fn=0; vn=0
        if fn>0.04: fn=0.04; vn=0
        vprev=v; v=vn; f=fn; fs.append(f); vs.append(v)
    return np.array(fs), np.array(vs)
fs,vs = sim_finger(cf, np.ones(9)); print('sim close from 0.04: f', np.round(fs,4)); print('   v', np.round(vs,3))
print('recorded train ep0 from tc=73: f', np.round(tr['obs'][0,73:83,60],4)); print('   v', np.round(tr['obs'][0,73:83,62],3))
fs,vs = sim_finger(cf, -np.ones(12), f0=0.0208); print('sim open from init 0.0208: f', np.round(fs,4))
print('recorded train ep0 open from start: f', np.round(tr['obs'][0,0:13,60],4), 'a7', np.round(tr['actions'][0,0:12,7],1))
```