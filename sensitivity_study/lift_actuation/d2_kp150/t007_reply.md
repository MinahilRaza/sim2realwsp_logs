HYPOTHESIS: A 2-step action delay on arm and gripper is the main cause. A stiffer arm (about 1.2x steady, 1.42x first step) adds to it, but "kp 1.5x" is only a candidate, and a change in cube weight or friction has not been excluded.

Run 6 doesn't support the predictor as I described it. With tau=0.1, v-prediction made joint_pos error worse in train (0.062 to 0.107) and improved it only from 0.297 to 0.255 in target. That run also left out the Jacobian (eef_pos, gripper_to_cube) and gripper terms I had announced, so those rows are unchanged by construction.
Several things I wrote earlier were wrong or too strong:
- **Stiffness:** I said it was matched "to three digits". Only the first-step ratio was computed, at two kp values I picked; the steady 1.22 was just sqrt(1.5), against 1.21 measured. Damping, effective inertia and action scale were never tested as alternatives.
- **Cube and slip:** I announced a joint-sag test but never ran it. Slip was "similar" only on a selected 16-vs-19 episode sample, and lateral jitter was 3x higher in target, so a cube weight or friction change is still open.
- **Ratios and ranges:** reach is 3-18 steps earlier (not 4-16), mean |command| on joints 0/2/4/6 is 2.5-7x (not 3-6x), and |acc| is 1.9-8x (not 2-4x). The gripper numbers I called steps were cumulative openings, and they match to about 0.1 mm, not exactly.

Next I check why v-prediction fails, using the displacement/velocity ratio by phase and the pending-action contribution. I also fit kp, damping and action scale to the step responses with a small ODE, a model of the data only, and run the sag test. If the pending-action terms carry most of the 2-step displacement, a velocity-only W0 edit is the wrong form. I record the corrections in the notes.

```python
from scipy.optimize import least_squares
A_tr, A_tg = tr['actions'].astype(float), tg['actions'].astype(float)
aM = A_tr[ms]
# 1) is joint_vel consistent with displacement? and how much of the 2-step displacement is explained by v vs by pending actions, by phase
def lab(o): return np.where(o[:,:,2]>0.845, 2, np.where(np.linalg.norm(o[:,:,7:10],axis=2)<0.04, 1, 0))  # 0 free,1 near,2 lifted
for nm,o,a,d in (('train',m,aM,0),('target',tgo,A_tg,2)):
    L=lab(o)
    for ph in (0,1,2):
        E,Ti=np.where(L[:,4:490]==ph); Ti=Ti+4
        if len(E)<100: continue
        q2=o[E,Ti+2,10:17]-o[E,Ti,10:17]; v=o[E,Ti,31:38]
        r_v=(v*q2).sum()/(v*v).sum()                        # tau that best maps v to 2-step displacement
        # add the actions that execute during the next two steps (known a-posteriori: a(t-d), a(t+1-d))
        a0=a[E,Ti-d,:7]; a1=a[E,Ti+1-d,:7]
        X=np.stack([v.ravel(),a0.ravel(),a1.ravel()],1); y=q2.ravel()
        c=np.linalg.lstsq(X,y,rcond=None)[0]
        ss=(y**2).sum()
        print('%-6s phase %d n=%6d | best tau %.4f s, R2 v-only(0.1s) %.3f best-tau %.3f | v+exec actions c=%s R2 %.3f | mean dq/0.05 / v(t) = %.3f'%(
            nm,ph,len(E),r_v,1-((y-0.1*v.ravel())**2).sum()/ss,1-((y-r_v*v.ravel())**2).sum()/ss,np.round(c,4),1-((y-X@c)**2).sum()/ss,
            ((o[E,Ti+1,10:17]-o[E,Ti,10:17])/0.05*v).sum()/(v*v).sum()))
# 2) ODE fit: goal reset each control step to q+s*0.05*a, qdd=kp*(goal-q)-2*z*sqrt(kp)*v ; compare step-response sequences of joint 1 (a=1 saturated), both envs
def stepresp(kp,z,s,n=10,sub=50):
    q=v=0.; out=[]; dt=0.05/sub
    for k in range(n):
        g=q+0.05*s; q0=q
        for _ in range(sub):
            v+=dt*(kp*(g-q)-2*z*np.sqrt(kp)*v); q+=dt*v
        out.append((q-q0)*1e3)
    return np.array(out)
obs_tr=np.diff(tro[ms,:11,11],axis=1).mean(0)*1e3; obs_tg=np.diff(tgo[:,:13,11],axis=1).mean(0)[2:12]*1e3
print('\nobs train', obs_tr); print('obs target (shifted by 2)', obs_tg)
fits={}
for nm,y in (('train',obs_tr),('target',obs_tg)):
    for tag,f in (('kp only (z=1,s=1)',lambda p:stepresp(p[0],1,1)),('kp,z (s=1)',lambda p:stepresp(p[0],p[1],1)),('kp50, z,s',lambda p:stepresp(50,p[0],p[1])),('kp,z,s',lambda p:stepresp(p[0],p[1],p[2]))):
        p0={'kp only (z=1,s=1)':[60.],'kp,z (s=1)':[60.,1.],'kp50, z,s':[1.,1.],'kp,z,s':[60.,1.,1.]}[tag]
        r=least_squares(lambda p:f(p)-y,p0); print('%-6s %-18s p=%s rmse %.4f mrad'%(nm,tag,np.round(r.x,3),np.sqrt((r.fun**2).mean())))
# 3) sag / load: ARX from free phase (per env), residual in the lifted phase (signed, per joint)
for nm,o,a,d in (('train',m,aM,0),('target',tgo,A_tg,2)):
    L=lab(o); res=[]; rf=[]
    for i in range(7):
        def design(ph):
            E,Ti=np.where(L[:,4:490]==ph); Ti=Ti+4
            X=np.stack([o[E,Ti,31+i],a[E,Ti-d,i],a[E,Ti-d-1,i]],1); return X,o[E,Ti+1,10+i]-o[E,Ti,10+i]
        X,y=design(0); c=np.linalg.lstsq(X,y,rcond=None)[0]; rf.append(1e3*(y-X@c).mean())
        X,y=design(2); res.append(1e3*(y-X@c).mean())
    print('%-6s residual bias (mrad/step) free %s | lifted %s'%(nm,np.round(rf,3),np.round(res,3)))
open('/work/notes.md','w').write('''# NOTES
- actions = policy(obs) to 3e-8 in both envs. Initial obs identical in matched episodes.
- TARGET: 2-step action delay on arm and gripper (FIR lags 0,1 ~ 0 for all joints; finger sequence shifted by 2 steps, within ~0.1 mm). Solid.
- TARGET arm response larger: step-1 ratio ~1.42, steady ~1.21. 'kp 75' is ONE candidate (only compared 50 vs 75), damping/inertia/scale alternatives untested before run 7.
- CORRECTIONS of earlier statements: reach is 3-18 steps earlier (not 4-16); |cmd| ratios 2.5-7 (not 3-6); |acc| ratio 1.9-8 (not 2-4);
  slip / sag / cube-weight checks were NOT really done before run 7, so cube weight or friction change is unexcluded.
- Run 6: velocity-only prediction (tau 0.1) worsened train joint error (0.062->0.107) and barely helped target (0.297->0.255). Jacobian/gripper terms were not tested.
- No edits saved yet.
''')
```