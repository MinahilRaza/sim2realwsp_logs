HYPOTHESIS: The target cubes are larger (half 2.4-2.5 cm). That changes physical contact on approach (open fingers clip the cube, and the contact spike triggers early closing). It also changes what the policy reads during the grasp/hold (fingers stop ~3.5-7 mm wider per finger), which may weaken its "grasped → lift and squeeze" behaviour, so it holds lower with a wavering gripper command.

The dynamics fit worked well for most joints (R² > 0.99), but the joint-1 gain is poorly identified (α ≈ 0.0002, confounded with velocity), so I cannot cleanly measure the load on the shoulder. On the other joints, the hold-phase residuals differ only modestly between environments (joint 3: −0.068 vs −0.020 action-equivalents; joint 5: −0.042 vs +0.004). That is a mild extra load, not obviously enough to explain a 1 cm lower hold. Next I will test whether the policy's input reading explains it. I will estimate a lift direction (eef-z change per unit joint action) from the training data. Then I will compute the policy's lift drive and gripper command on target hold states, as recorded and with the finger positions counterfactually moved closed by 3.5 mm and 7 mm (training-like). If narrowing the finger reading raises the lift drive and the grip command toward the training values, the gripper_qpos pathway is a cause. If nothing changes, the lower hold is physical.

```python
# Jacobian of eef z wrt joint pos from hold-phase data (train + target, same kinematics)
def jac_data(D,nE):
    dq=[];dz=[]
    for e in range(nE):
        o=D['obs'][e]
        q=o[:,10:17]; z=o[:,47]
        m=(o[:-1,2]>0.83)&(np.arange(499)>=100)
        dq.append((q[1:]-q[:-1])[m]); dz.append((z[1:]-z[:-1])[m])
    return np.concatenate(dq),np.concatenate(dz)
dq1,dz1=jac_data(tr,100)
Jz,*_=np.linalg.lstsq(np.c_[dq1,np.ones(len(dq1))],dz1,rcond=None)
r=dz1-np.c_[dq1,np.ones(len(dq1))]@Jz
print('Jz',Jz[:7].round(3),'R2',1-r.var()/dz1.var())
Jz=Jz[:7]
def lift(a): return a[:,:7]@Jz   # relative units
def hold_mask(D,nE):
    M=[]
    for e in range(nE):
        o=D['obs'][e]; d=np.linalg.norm(o[:,7:10],axis=1)
        M.append((np.arange(500)>=150)&(o[:,2]>0.83)&(d<0.03))
    return np.array(M)
Mt=hold_mask(tr,100); Mg=hold_mask(tg,20)
Ot=tr['obs'][Mt]; Og=tg['obs'][Mg]
at=act(Ot); ag=act(Og)
print('TRAIN hold: lift %.4f grip %.3f  frac grip<0 %.3f'%(lift(at).mean(), at[:,7].mean(), (at[:,7]<0).mean()))
print('TARGET hold: lift %.4f grip %.3f  frac grip<0 %.3f'%(lift(ag).mean(), ag[:,7].mean(), (ag[:,7]<0).mean()))
for dlt in [0.0035,0.007,0.0105]:
    X=Og.copy(); X[:,56]-=dlt; X[:,57]+=dlt
    a=act(X); print('target fingers -%.4f: lift %.4f grip %.3f frac<0 %.3f'%(dlt,lift(a).mean(),a[:,7].mean(),(a[:,7]<0).mean()))
for dlt in [0.0035,0.007]:
    X=Ot.copy(); X[:,56]+=dlt; X[:,57]-=dlt
    a=act(X); print('train fingers +%.4f: lift %.4f grip %.3f frac<0 %.3f'%(dlt,lift(a).mean(),a[:,7].mean(),(a[:,7]<0).mean()))
```