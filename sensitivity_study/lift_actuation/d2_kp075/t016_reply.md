HYPOTHESIS: The target's 2-step action delay plus softer arm (kp ≈ 37.5 vs 50) makes the policy's loop gain too high in certain joint directions. The resulting ~9-step limit cycle wobbles the approach, triggers the gripper at random heights and opens it during hold.

Run 15 failed numerically. The companion matrix has repeated zero eigenvalues from the delay chain and the rows of saturated actions, so its eigenvector matrix is singular. No conclusion can be drawn. I use scipy's left and right eigenvectors instead, which do not need the inverse, and re-run the same analysis. The outcome to look for is unchanged: participation concentrated in joints 0, 2, 4-6 would support the lateral-only gain, while strong participation of joints 1 and 3 would mean that these too need reduction.

```python
import scipy.linalg as sl
def loopM(W,o,held,kp,delay):
    K=pol_gain(W,o); D=featJ(o[10:17],held); Kq=(K@D)[:7]; Kv=K[:7,31:38]; Ka=K[:7,38:45]
    Qv,Qu,Vv,Vu,Av,Au=plant(kp); I=np.eye(7); nb=3+delay; M=np.zeros((7*nb,7*nb)); a_row=np.zeros((7,7*nb)); a_row[:,:7]=Kq; a_row[:,7:14]=Kv; a_row[:,14:21]=Ka
    u=np.zeros((7,7*nb)); u[:,7*(nb-1):]=I
    M[:7,:7]=I; M[:7,7:14]=Qv*I; M[:7]+=Qu*u; M[7:14,7:14]=Vv*I; M[7:14]+=Vu*u; M[14:21,7:14]=Av*I; M[14:21]+=Au*u; M[21:28]=a_row
    for d in range(1,delay): M[21+7*d:28+7*d,21+7*(d-1):28+7*(d-1)]=I
    return M
def mode_part(W,o,held,kp=37.5,delay=2):
    M=loopM(W,o,held,kp,delay); ev,L,V=sl.eig(M,left=True,right=True); out=np.zeros(7); n=0
    for k in range(len(ev)):
        if abs(ev[k])>1.03:
            p=np.abs(L[:,k].conj()*V[:,k])
            pj=sum(p[7*b:7*b+7] for b in range(3+delay)); out+=pj/pj.sum(); n+=1
    return out/max(n,1),n
for nm,S_,held in [('approach',ap,False),('grasp',gr,False),('hold',ho,True)]:
    r=[mode_part(Wo,o,held) for o in S_]; P_=np.array([x[0] for x in r if x[1]>0]); print(nm,'unstable-mode joint participation',P_.mean(0),'n states',len(P_),'/',len(S_),'mean # modes',np.mean([x[1] for x in r]))
for c,gv in cl.items() if 'cl' in globals() else []: print('%-28s'%c,scan2(rows(Wo,gv)))
```