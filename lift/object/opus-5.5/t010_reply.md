HYPOTHESIS: The target cubes are larger (half 2.4-2.5 cm vs 2.0-2.2 cm). During the approach the open fingers touch the larger cube's top edges, and the contact transient (joint_acc spike) triggers the policy's learned "contact → close" reflex while the gripper is still above the cube. During the hold, the heavier and/or wider-gripped cube settles about 1 cm lower, leaving it at the 0.84 m threshold.

In ep 18 the first non-cube observation difference at step 74 is a joint_acc jump of 1.34σ, a contact impulse, and the gripper command rises at that same step. So the early close is the policy reacting to physical contact, not to the shifted cube_z reading (the cube_z correction changed the command by only ~0.01). The failures and low-return episodes split into approach collisions (ep 2, 6, 16, 18) and low holds (ep 1, 10, 15, 3). For the low hold I must separate a heavier load (physics) from a shifted set point (input reading). Next I will fit a simple per-joint dynamics model on training free-motion steps (no cube in hand): Δq_{t+1} ≈ α·a_t + β·q̇_t + γ. Then I will compare its residuals ("sag") during holding in training vs target. A clearly larger downward residual in the target would mean a heavier load. Similar residuals would mean the lower hold comes from the policy's own set point.

```python
def dyn_data(D, nE, phase):
    X=[];Y=[];info=[]
    for e in range(nE):
        o=D['obs'][e]; a=D['actions'][e]
        q=o[:,10:17]; qd=o[:,31:38]
        d=np.linalg.norm(o[:,7:10],axis=1)
        for t in range(1,499):
            if phase=='free' and not (10<=t<=65): continue
            if phase=='hold':
                if not (t>=150 and o[t,2]>0.83 and d[t]<0.03 and o[t+1,2]>0.83): continue
            X.append(np.r_[a[t,:7],qd[t]]); Y.append(q[t+1]-q[t]); info.append((e,t))
    return np.array(X),np.array(Y),info
Xf,Yf,_=dyn_data(tr,100,'free')
coef=[]
for j in range(7):
    A_=np.c_[Xf[:,j],Xf[:,7+j],np.ones(len(Xf))]
    c,*_=np.linalg.lstsq(A_,Yf[:,j],rcond=None); coef.append(c)
    r=Yf[:,j]-A_@c
    print(j,'alpha %.4f beta %.4f gamma %.5f  R2 %.4f'%(c[0],c[1],c[2],1-r.var()/Yf[:,j].var()))
coef=np.array(coef)
def resid(X,Y):
    return np.stack([Y[:,j]-(coef[j,0]*X[:,j]+coef[j,1]*X[:,7+j]+coef[j,2]) for j in range(7)],1)
Xh,Yh,_=dyn_data(tr,100,'hold'); Xg,Yg,_=dyn_data(tg,20,'hold')
print('n hold train',len(Xh),'target',len(Xg))
print('train hold residual mean', resid(Xh,Yh).mean(0)*1e3, '(mrad/step)')
print('target hold residual mean', resid(Xg,Yg).mean(0)*1e3)
print('train hold residual / alpha (equiv action)', resid(Xh,Yh).mean(0)/coef[:,0])
print('target hold residual / alpha (equiv action)', resid(Xg,Yg).mean(0)/coef[:,0])
```