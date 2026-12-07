HYPOTHESIS: The target cube is not only larger but much heavier than size scaling alone predicts (a consistent ~0.1 mm/step extra downward drift of the eef while holding, ~18× the predicted effect of the 1.6× size-based mass increase). The policy's equilibrium hold height therefore sags to the 0.84 m threshold. Separately, the larger cube clips the open fingers on approach and triggers premature closing.

With the same actions and velocity, the target eef falls 9.7e-5 m/step more than training predicts while the cube is held. The value is very uniform across all 19 episodes with a hold (−0.081 to −0.105 e-3). The training mass trend predicts only −5.5e-6 for the bigger cube at the same density. Free-arm motion before contact is identical in both environments, so the extra load appears only with the cube in hand, which points to a heavier cube. Next I will quantify that extra load per joint in action units. I will fit a coupled joint-dynamics model (Δq_{t+1} = A·a_t + B·q̇_t + c) on training steps with the cube held, then solve for the action offset that cancels the target residual. I will also check that the residual is ~0 when the gripper is closed on the cube while it still rests on the table (no lifted weight). A near-zero on-table residual together with a consistent in-air residual would confirm the extra weight as the cause of the low hold.

```python
def jd(D,nE,cond):
    X=[];Y=[];E=[]
    for e in range(nE):
        o=D['obs'][e]; a=D['actions'][e]; q=o[:,10:17]; qd=o[:,31:38]
        d=np.linalg.norm(o[:,7:10],axis=1); sep=o[:,56]-o[:,57]
        for t in range(1,499):
            if cond=='air': ok = t>=90 and o[t,2]>0.835 and o[t+1,2]>0.835 and d[t]<0.03
            elif cond=='free': ok = 10<=t<=65
            elif cond=='table': ok = t>=75 and o[t,2]<0.826 and o[t+1,2]<0.826 and sep[t]<0.075 and d[t]<0.03 and np.abs(o[t,31:38]).max()<0.2
            if ok: X.append(np.r_[a[t,:7],qd[t],1.0]); Y.append(q[t+1]-q[t]); E.append(e)
    return np.array(X),np.array(Y),np.array(E)
Xa,Ya,_=jd(tr,100,'air'); Xf2,Yf2,_=jd(tr,100,'free')
Xall=np.r_[Xa,Xf2]; Yall=np.r_[Ya,Yf2]
# model: Delta q = A a + diag(B) qd + c  ; fit with full A (7x7), full qd coupling too (7x7) for robustness
C,*_=np.linalg.lstsq(Xall,Yall,rcond=None)   # (15,7)
R=Yall-Xall@C; print('R2 per joint', (1-R.var(0)/Yall.var(0)).round(4))
A_=C[:7].T  # (7 joints x 7 actions)
for nm,(D,n) in {'train':(tr,100),'target':(tg,20)}.items():
    for cond in ['free','table','air']:
        X_,Y_,E_=jd(D,n,cond)
        if len(X_)<10: print(nm,cond,'n',len(X_)); continue
        r=(Y_-X_@C).mean(0)
        da=np.linalg.solve(A_, -r)   # action offset needed to cancel residual
        print(f'{nm:6s} {cond:5s} n={len(X_):5d} resid(mrad/step)={(r*1e3).round(3)}  cancel_action={da.round(3)}')
```