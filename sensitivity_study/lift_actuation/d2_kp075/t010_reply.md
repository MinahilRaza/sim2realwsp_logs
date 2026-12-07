HYPOTHESIS: The target's 2-step action delay plus softer arm (kp ≈ 37.5 vs 50) makes the policy's arm loop gain too high for the added lag. The result is a ~9-step limit cycle that wobbles the approach, mis-times the close and lift, and chatters the gripper.

Scaling the arm output rows is the edit that stabilises every phase in the target. At g = 0.5 the spectral radius is ≤ 1.01 in approach, grasp and hold, and at g = 0.35 it is ≤ 0.99, while the training loop stays stable too. Removing acc/vel or adding lead alone does not. One concern is that joints 1 and 3 are saturated in approach (raw rms 2.2 and 1.4), so a uniform scale would slow lateral correction more than the descent. Scaling also changes the velocity the gripper and lift decisions read, so before choosing I check two things with counterfactual passes. (1) On slowed velocity and acc inputs, when does the gripper close in z and when does the arm command lift? (2) Does the close/lift decision depend on gripper width? If the policy lifts on position alone, slower motion without a gripper correction could close early and miss.

```python
def set_vel(X,s):
    Y=X.copy(); Y[...,31:45]*=s; return Y
# state-based grid: training approach/grasp states t=50..110 binned by z offset (gripper_to_cube z), before grasp (fw>.07)
T_=tr['obs'][:,40:115].reshape(-1,60); z=T_[:,9]; f_=T_[:,56]-T_[:,57]; pre=f_>.07
r0=raw(T_); 
Jz=lambda o: None
def vz(W,X):
    a=np.clip(policy_forward(W,X)[5][:,:7],-1,1); return .141*np.array([(Jac(q)@ai)[2] for q,ai in zip(X[:,10:17],a)])*1e3/20  # mm per step steady state
print('bin z(mm) | n | raw grip cmd (vel as is) | vel*0.5 | vel=0 | fw of 2-step-slower... | vz mm/step: as is, vel*.5, vel=0')
for lo,hi in [(-60,-50),(-50,-40),(-40,-30),(-30,-20),(-20,-15),(-15,-10),(-10,-5),(-5,0),(0,10)]:
    q=pre&(z*1e3>=lo)&(z*1e3<hi)
    if q.sum()<5: continue
    X=T_[q]; g0=raw(X)[:,7]; g5=raw(set_vel(X,.5))[:,7]; g_0=raw(set_vel(X,0))[:,7]
    print('%4d..%4d n=%4d grip: %.2f (%.2f>0) | %.2f (%.2f>0) | %.2f (%.2f>0) || vz: %.2f %.2f %.2f'%(lo,hi,q.sum(),g0.mean(),(g0>0).mean(),g5.mean(),(g5>0).mean(),g_0.mean(),(g_0>0).mean(),vz(Wo,X).mean(),vz(Wo,set_vel(X,.5)).mean(),vz(Wo,set_vel(X,0)).mean()))
# where does the first close command happen (train, target): z and xy offset at first positive cmd of the sequence leading to the grasp
for nm,Ob,Ac in [('train',O,A),('target',P,B)]:
    zs=[];xy=[]
    for e in range(20):
        t=np.argmax(Ac[e,50:200,7]>0)+50; zs.append(Ob[e,t,9]*1e3); xy.append(np.linalg.norm(Ob[e,t,7:9])*1e3)
    print(nm,'first close cmd z (mm)',np.round(np.array(zs)),'xy err',np.round(xy))
# does the arm's vertical action depend on the finger width at near-grasp states? (counterfactual: set fingers to closed width .046 / open .08)
q=(z*1e3>-15)&(z*1e3<0)&pre; X=T_[q]
for w in (.08,.046,.02):
    Y=X.copy(); Y[:,56]=w/2; Y[:,57]=-w/2; print('near-grasp, fingers at',w,'vz mm/step',vz(Wo,Y).mean(),'grip cmd',raw(Y)[:,7].mean())
```