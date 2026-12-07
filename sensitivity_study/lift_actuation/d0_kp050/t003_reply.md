HYPOTHESIS: The arm's effective actuation is weaker in the target (first-step velocity about 0.55x of training for the same action, consistent with a lower joint-controller stiffness kp), so the arm moves more slowly and sags more under load; friction or a heavier cube may add to it.

From identical states and identical actions, every joint reaches about 0.55x of the training velocity after one step (e.g. a=1: 0.0483 vs 0.0879), and the regression coefficient on the action falls from 0.0025 to 0.0011, while the coefficient on velocity rises. That resembles lower kp with lower damping, as in a "critically damped" controller, rather than more friction, but small actions (joint 6 with a=0.1: 0.0029 vs 0.0001) are cut more than proportionally, so friction has to be separated out. Now I fit v' = alpha v + beta a + c - f*sign(v) on free-motion steps (before the fingers close) per joint, and check for delay by including the previous action. A kp change would predict no friction and no delay terms, the same ratio for all joints, and steady-state velocity gain beta/(1-alpha) scaling as sqrt(kp). Refutation would be a large sign term or a significant lagged action.

```python
def collect(d, sel=None, tmax=None, free=True):
    out=[]
    for e in (range(len(d['obs'])) if sel is None else sel):
        o=d['obs'][e]; a=d['actions'][e]
        v=o[:,F['joint_vel']]
        d2c=np.linalg.norm(o[:,F['gripper_to_cube_pos']],axis=1)
        for t in range(2,499):
            if free and d2c[t]<0.06: continue
            out.append(np.r_[v[t],a[t,:7],a[t-1,:7],v[t+1],o[t,F['joint_pos']],e,t])
    return np.array(out)
T={}
for n,d in (('train',tr),('target',tg)):
    D=collect(d); T[n]=D; print(n,len(D))
    for j in range(7):
        v,a,ap,vn=D[:,j],D[:,7+j],D[:,14+j],D[:,21+j]
        s=np.sign(v)*(np.abs(v)>0.005)
        for lab,X in (('v,a',np.c_[v,a,np.ones_like(v)]),('v,a,ap,sgn',np.c_[v,a,np.ones_like(v),ap,s])):
            c=np.linalg.lstsq(X,vn,rcond=None)[0]; r=vn-X@c
            extra='' if len(c)==3 else ' prevA %.4f sign %.5f'%(c[3],c[4])
            print('  j%d %-11s alpha %.4f beta %.4f ss gain %.4f const %.5f%s resid %.5f'%(j,lab,c[0],c[1],c[1]/(1-c[0]),c[2],extra,r.std()))
# magnitude dependence of first-step response for rest states (|v|<0.004)
for n in T:
    D=T[n]
    print(n,'from rest: ratio v_next/a by |a| bin (joint 6, 4, 2, 0)')
    for j in (0,2,4,6):
        v,a,vn=D[:,j],D[:,7+j],D[:,21+j]; m=np.abs(v)<0.003
        row=[]
        for lo,hi in ((0.02,.1),(.1,.2),(.2,.4),(.4,.7),(.7,1.01)):
            k=m&(np.abs(a)>=lo)&(np.abs(a)<hi); row.append('%.4f(%d)'%(np.median(vn[k]/a[k]),k.sum()) if k.sum()>2 else 'na')
        print('  j',j,row)
```