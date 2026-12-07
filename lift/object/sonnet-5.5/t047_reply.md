HYPOTHESIS: The forward kinematics reproduces eef_pos to 0.05 mm rms, so I can compute the true per-step Jacobian and see exactly what Cartesian motion each action commands. The target's problem is still weak lateral correction against reduced clearance (mode A) plus hold sag (mode B).

I will compute J(q) by finite differences along the recorded trajectories. First I check how the realised eef step relates to the commanded step 0.05·J·a, to get a lag factor. Then I measure the policy's true Cartesian approach gains: commanded velocity in x, y and z against the g2c error in each axis, by multi-regression in the approach phase, for the original policy. This replaces my crude J fit. It shows how much y-correction the policy really commands, and whether a clean "y-gain" exists that a small, targeted edit could scale.

```python
def jac_batch(Q, p=FKP, eps=1e-5):
    base = fk_panda(Q,p)[0]; Jm=np.zeros((len(Q),3,7))
    for i in range(7):
        Qp=Q.copy(); Qp[:,i]+=eps; Jm[:,:,i]=(fk_panda(Qp,p)[0]-base)/eps
    return Jm
def cart_cmd(O, A):  # commanded eef displacement if joint targets reached: 0.05*J*a
    sh=O.shape[:-1]; Jm=jac_batch(O.reshape(-1,60)[:,10:17]); 
    return (0.05*np.einsum('nij,nj->ni',Jm,A.reshape(-1,8)[:,:7])).reshape(sh+(3,)), Jm.reshape(sh+(3,7))
Ctr,Jtr = cart_cmd(Otr,Atr); Ctg,Jtg = cart_cmd(Otg,Atg)
# realised vs commanded
for nm,O,C,A in (('train',Otr,Ctr,Atr),('target',Otg,Ctg,Atg)):
    v = O[:,1:,45:48]-O[:,:-1,45:48]
    ap = np.zeros(v.shape[:2],bool); ap[:,5:70]=True; ap&=(A[:,:-1,7]<0)
    for k,l in enumerate('xyz'):
        sl = np.polyfit(C[:,:-1,k][ap], v[...,k][ap],1); r=np.corrcoef(C[:,:-1,k][ap], v[...,k][ap])[0,1]
        print(nm,l,'realised = %.3f*commanded + %.5f  corr %.3f'%(sl[0],sl[1],r))
# policy's Cartesian gains in approach: regress commanded displacement on g2c (x,y,z)
for nm,O,C,A in (('train',Otr,Ctr,Atr),('target',Otg,Ctg,Atg)):
    ap = np.zeros(A.shape[:2],bool); ap[:,3:70]=True; ap&=(A[...,7]<0)
    X = np.c_[O[...,7][ap],O[...,8][ap],O[...,9][ap],np.ones(ap.sum())]
    for k,l in enumerate('xyz'):
        c = np.linalg.lstsq(X, C[...,k][ap], rcond=None)[0]
        print(nm,'cmd d'+l+' (mm/step) per mm of g2c (x,y,z), const(mm):', np.round(c[:3],3), round(c[3]*1000,3))
```