HYPOTHESIS: the policy closes the gripper when it perceives low joint velocities (its "arrived" cue) and uses velocity feedback for the arm; the target arm (2-step dead time + half stiffness, ω≈5 vs 7 rad/s) responds with only ≈0.62× the velocity for the same commands, so the cue fires too early and the coordination breaks.

The AR plant fit is biased (sustained velocity of joints 1 and 3 underestimated by 10–25%), which made the surrogate too slow. The physics suggests an exact one-step map: for a critically damped joint-space controller with goal reset every step, v[t+1] = A·v[t] + B·a[t−d] with A = (1−ωT)e^{−ωT}, B = 0.05·ω²·T·e^{−ωT}; for ω=7.07 (kp=50, robosuite uses the mass matrix so all joints share ω) this gives A=0.457, B=0.0866 and a steady-state 0.159 rad/s as recorded; for the target ω=5, d=2 gives A=0.584, B=0.0487 (matching the fitted lag-2 tap 0.047). I will fit (A, B) per joint by least squares in both environments, check the implied ω against these predictions, and re-validate the open-loop fidelity (velocity magnitudes and integrated positions).

```python
def fit_AB(env, d, E):
    res=[]
    for j in range(7):
        X=[];Y=[]
        for e in range(E):
            v=env['obs'][e,:,35+j]; a=env['actions'][e,:,j]
            for t in range(d,499):
                X.append([v[t], a[t-d]]); Y.append(v[t+1])
        X=np.array(X);Y=np.array(Y); c,_,_,_=lstsq(X,Y,rcond=None); r2=1-((X@c-Y)**2).mean()/Y.var(); res.append([c[0],c[1],r2])
    return np.array(res)
AB_tr=fit_AB(tr,0,30); AB_tg=fit_AB(tg,2,20)
print('train per joint [A, B, R2]:'); print(np.round(AB_tr,4))
print('target per joint [A, B, R2]:'); print(np.round(AB_tg,4))
for w_ in [7.07, 5.0]:
    T=0.05; print('omega',w_,'-> A=%.4f B=%.4f ss=%.4f'%((1-w_*T)*np.exp(-w_*T), 0.05*w_**2*T*np.exp(-w_*T), 0.05*w_**2*T*np.exp(-w_*T)/(1-(1-w_*T)*np.exp(-w_*T))))
# also check target with d=1 and d=3 for comparison of R2
for d in [1,3]:
    print('target d=%d mean R2'%d, np.round(fit_AB(tg,d,20)[:,2].mean(),4))
def sim_v2(AB, a, d):
    T=a.shape[0]; v=np.zeros((T,7))
    for t in range(T-1):
        ad = a[t-d] if t-d>=0 else np.zeros(7)
        v[t+1]=AB[:,0]*v[t]+AB[:,1]*ad
    return v
for name, env, AB, d in [('train', tr, AB_tr, 0), ('target', tg, AB_tg, 2)]:
    rat=[]; qerr=[]
    for e in range(20):
        a=env['actions'][e,:,:7]; vs=sim_v2(AB,a,d); vr=env['obs'][e,:,35:42]
        rat.append(np.abs(vs[5:]).mean(0)/np.abs(vr[5:]).mean(0))
        qs=env['obs'][e,0,14:21]+np.cumsum(np.vstack([np.zeros(7),(vs[1:]+vs[:-1])/2*0.05]),0)
        qerr.append(np.abs(qs-env['obs'][e,:,14:21]).mean(0))
    print(name, 'mean|v| sim/rec', np.round(np.mean(rat,0),3), '| mean|q err|', np.round(np.mean(qerr,0),4))
```