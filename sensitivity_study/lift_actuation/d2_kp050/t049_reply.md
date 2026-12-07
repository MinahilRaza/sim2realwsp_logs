HYPOTHESIS: The target arm responds 2 steps late and about 0.7× as fast. Under that delay the policy's arm feedback loop becomes a 1.5 Hz limit cycle, and its low-frequency velocity swings pass into the gripper output and trigger premature, high grasps.

Run 48 gave the measurement relations: joint_acc ≈ 12.7·v[t] − 13.8·v[t−1] (R² 0.996) and Δq ≈ 0.0295·v[t] + 0.021·v[t−1] (R² 0.9999). The kinematic Jacobians fit well for eef position and quaternions (R² 0.88–0.99) in both phases. Gripper-to-cube fits well pre-grasp, and cube_pos follows the eef in the hold phase. I now compose these with the policy's input sensitivities (finite-difference forward passes, no autograd) to get the linearised feedback gains K_q, K_v and K_acc of the 7 arm outputs at recorded pre-grasp and hold states. I close the loop with the data-fitted ARX plants (run 44) to get closed-loop eigenvalues. Two outcomes would validate the model: the training plant should come out stable or marginal with any weak mode near 10 Hz, and the target plant should come out unstable or near-unstable with a dominant mode around 1.3–1.8 Hz, as observed. If the model doesn't reproduce the observed 1.5 Hz oscillation, the instability comes from something other than the arm position/velocity loop.

```python
cacc=(c1[0],c1[1]); cdq=(c2[0],c2[1])
nf={f:F[f].stop-F[f].start for f in feat}
def perturb_q(o, j, eps, J):
    o=o.copy()
    q=o[:,F['joint_pos']][:,j]+eps
    o[:,F['joint_pos'].start+j]=q
    o[:,F['joint_pos_cos'].start+j]=np.cos(q); o[:,F['joint_pos_sin'].start+j]=np.sin(q)
    k=0
    for f in feat:
        o[:,F[f]]+=J[k:k+nf[f],j]*eps; k+=nf[f]
    return o
def policy_jac(W, obs, J, eps=2e-3):
    Kq=np.zeros((8,7));Kv=np.zeros((8,7));Ka=np.zeros((8,7))
    for j in range(7):
        Kq[:,j]=((pre_out(W,perturb_q(obs,j,eps,J))-pre_out(W,perturb_q(obs,j,-eps,J)))/(2*eps)).mean(0)
        for K,fn,ee in [(Kv,'joint_vel',0.02),(Ka,'joint_acc',0.5)]:
            o1=obs.copy();o2=obs.copy(); o1[:,F[fn].start+j]+=ee; o2[:,F[fn].start+j]-=ee
            K[:,j]=((pre_out(W,o1)-pre_out(W,o2))/(2*ee)).mean(0)
    return Kq,Kv,Ka
def states(D, idxs, phase):
    S=[]
    for e in idxs:
        o=D['obs'][e]; z=o[:,F['cube_pos']][:,2]
        tl=int(np.argmax(z>0.84)) if (z>0.84).any() else 500
        ts=np.arange(40,tl-15) if phase=='pre' else np.arange(tl+20,499)
        S.append(o[ts])
    return np.vstack(S)
Spre=states(tr,range(100),'pre'); Shold=states(tr,range(100),'hold')
Kpre=policy_jac(W,Spre,Jpre); Khold=policy_jac(W,Shold,Jhold)
def closed_loop(K, models, gain=None):
    Kq,Kv,Ka=[k[:7] for k in K]
    na,nb=4,6
    # state: q(7), v[t..t-3](28), a[t-1..t-5](35)
    n=7+7*na+7*(nb-1); M=np.zeros((n,n))
    iq=lambda j:j; iv=lambda i,j:7+7*i+j; ia=lambda L,j:7+7*na+7*(L-1)+j
    # a[t] as linear function of state
    Arow=np.zeros((7,n))
    for k in range(7):
        for j in range(7):
            Arow[k,iq(j)]+=Kq[k,j]; Arow[k,iv(0,j)]+=Kv[k,j]+Ka[k,j]*cacc[0]; Arow[k,iv(1,j)]+=Ka[k,j]*cacc[1]
    if gain is not None: Arow=gain[:,None]*Arow
    Vnext=np.zeros((7,n))
    for j in range(7):
        al,be,_=models[j]
        for i in range(na): Vnext[j,iv(i,j)]+=al[i]
        Vnext[j]+=be[0]*Arow[j]
        for L in range(1,nb): Vnext[j,ia(L,j)]+=be[L]
    for j in range(7):
        M[iq(j)]=np.eye(n)[iq(j)]+cdq[0]*Vnext[j]; M[iq(j),iv(0,j)]+=cdq[1]
        M[iv(0,j)]=Vnext[j]
        for i in range(1,na): M[iv(i,j),iv(i-1,j)]=1
        M[ia(1,j)]=Arow[j]
        for L in range(2,nb): M[ia(L,j),ia(L-1,j)]=1
    ev=np.linalg.eigvals(M); i=np.argmax(np.abs(ev))
    top=sorted(ev,key=lambda z:-abs(z))[:6]
    return abs(ev[i]), [ (round(abs(z),3), round(abs(np.angle(z))/(2*np.pi*0.05),2)) for z in top]
for ph,K in [('pre',Kpre),('hold',Khold)]:
    print(ph,"Kq diag",np.round(np.diag(K[0][:7]),2),"Kv diag",np.round(np.diag(K[1][:7]),2),"Ka diag",np.round(np.diag(K[2][:7]),3))
    for env,m in [('train',mtr),('target',mtg)]:
        print(f"  {env}: rho, top modes (|z|, Hz):", closed_loop(K,m))
```