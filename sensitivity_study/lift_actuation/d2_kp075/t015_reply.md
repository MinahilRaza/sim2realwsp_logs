HYPOTHESIS: The target's 2-step action delay plus softer arm (kp ≈ 37.5 vs 50) makes the policy's loop gain too high in certain joint directions. The resulting ~9-step limit cycle wobbles the approach, triggers the gripper at random heights and opens it during hold.

The quasi-static lift works: with fingers closed the arm rises (vz > 0 in 82-98% of states) from 0.822 up to a resting height of ~0.846-0.85, which is above the success height. There is a weakness in the uniform-gain plan. With zero velocity the open gripper has an equilibrium at z ≈ -15 mm, where the command is positive in only 21%. Training gets past this point on momentum (positive velocity feedback), which slowing the arm removes, so u.5 could hover and never close. A better-targeted edit needs to know which joints carry the unstable mode. If the instability lives in the lateral/rotation joints (0, 2, 4-6), I can scale only those rows and leave the descent/lift joints 1 and 3 fast. I compute joint participation of the unstable eigenvectors in the target and compare row-specific gain edits.

```python
def mode_part(W,o,held,kp,delay,thr=1.0):
    K=pol_gain(W,o); D=featJ(o[10:17],held); Kq=(K@D)[:7]; Kv=K[:7,31:38]; Ka=K[:7,38:45]
    Qv,Qu,Vv,Vu,Av,Au=plant(kp); I=np.eye(7); nb=3+delay; M=np.zeros((7*nb,7*nb)); a_row=np.zeros((7,7*nb)); a_row[:,:7]=Kq; a_row[:,7:14]=Kv; a_row[:,14:21]=Ka
    u=np.zeros((7,7*nb)); u[:,7*(nb-1):]=I
    M[:7,:7]=I; M[:7,7:14]=Qv*I; M[:7]+=Qu*u; M[7:14,7:14]=Vv*I; M[7:14]+=Vu*u; M[14:21,7:14]=Av*I; M[14:21]+=Au*u; M[21:28]=a_row
    for d in range(1,delay): M[21+7*d:28+7*d,21+7*(d-1):28+7*(d-1)]=I
    ev,V=np.linalg.eig(M); L=np.linalg.inv(V); out=np.zeros(7); n=0
    for k in range(len(ev)):
        if abs(ev[k])>thr+.03:
            p=np.abs(V[:7,k]*L[k,:7]); p/=p.sum(); out+=p; n+=1
    return out/max(n,1),n
for nm,S_,held in [('approach',ap,False),('grasp',gr,False),('hold',ho,True)]:
    r=[mode_part(Wo,o,held,37.5,2) for o in S_]; P_=np.array([x[0] for x in r if x[1]>0]); print(nm,'unstable-mode joint participation (q0..q6)',P_.mean(0),'states with unstable modes',len(P_),'/',len(S_),'mean number',np.mean([x[1] for x in r]))
def lat(g,g1=1.,g3=1.): return [g,g1,g,g3,g,g,g]
def lat2(g,g56,g1=1.,g3=1.): return [g,g1,g,g3,g,g56,g56]
cl={'lat.5':lat(.5),'lat.4':lat(.4),'lat.35':lat(.35),'lat.4 1:.7 3:.7':lat(.4,.7,.7),'lat.4 1:.8 3:.6':lat(.4,.8,.6),'lat.45 1:.6 3:.6':lat(.45,.6,.6),'lat.5 5,6:.3 1:.8 3:.8':lat2(.5,.3,.8,.8)}
for c,gv in cl.items(): print('%-28s'%c,scan2(rows(Wo,gv)))
```