HYPOTHESIS: the policy closes the gripper when it perceives low joint velocities and uses velocity/acceleration feedback for the arm; the target arm (2-step dead time + half stiffness) responds with ≈0.62× velocity and ≈0.53× acceleration, so the gripper cue fires early and the arm's bang-bang stabilisation turns into slow limit cycles.

No single-factor edit helps the target plant in the surrogate (14 → 16–20%, within noise) and all cost training-plant success, so before going further I need the surrogate to be less biased: its gripper closes at a median 2.7 cm above the carton centre versus 5.7 cm in the recordings, which then produces unrealistic low grasps and no lift. Because the gripper decision is very sensitive to velocity scale, a ~10% over-estimate of velocities by the idealised plant could cause this; I will calibrate the plant on the contact-free approach phase (shared A, B fitted on pre-grasp steps in each environment) and check whether the surrogate then reproduces the recorded close height and the recorded success rates better.

```python
def fit_shared_AB(env, d, E, pre_grasp=True):
    X=[];Y=[]
    for e in range(E):
        tg_=env['phase_first_step'][e,1]; T = (tg_ if tg_>0 else 500) if pre_grasp else 500
        v=env['obs'][e,:,35:42]; a=env['actions'][e,:,:7]
        for t in range(d, min(T,499)):
            X.append(np.stack([v[t], a[t-d]],1)); Y.append(v[t+1])
    X=np.concatenate(X); Y=np.concatenate(Y); c,_,_,_=lstsq(X,Y,rcond=None); r2=1-((X@c-Y)**2).mean()/Y.var()
    return c, r2
c_tr, r2tr = fit_shared_AB(tr,0,100); c_tg, r2tg = fit_shared_AB(tg,2,20)
print('train pre-grasp shared A,B = %.4f %.4f (R2 %.3f) ss=%.4f'%(c_tr[0],c_tr[1],r2tr,c_tr[1]/(1-c_tr[0])))
print('target pre-grasp shared A,B = %.4f %.4f (R2 %.3f) ss=%.4f'%(c_tg[0],c_tg[1],r2tg,c_tg[1]/(1-c_tg[0])))
# per-joint pre-grasp
for j in range(7):
    X=[];Y=[]
    for e in range(100):
        tg_=tr['phase_first_step'][e,1]; T=tg_ if tg_>0 else 500
        v=tr['obs'][e,:,35+j]; a=tr['actions'][e,:,j]
        X.append(np.stack([v[:T-1], a[:T-1]],1)); Y.append(v[1:T])
    X=np.concatenate(X);Y=np.concatenate(Y); c,_,_,_=lstsq(X,Y,rcond=None); print('  train joint',j,'A %.3f B %.4f ss %.3f'%(c[0],c[1],c[1]/(1-c[0])))
```