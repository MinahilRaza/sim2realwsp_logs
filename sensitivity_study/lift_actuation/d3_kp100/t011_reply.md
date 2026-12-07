HYPOTHESIS: A pure constant 3-step (0.15 s) delay on all actions pushes the high-gain feedback directions of the policy into a 10-16 step limit cycle that disturbs the grasp and swings the gripper command open.

The run failed on a bookkeeping bug: a design with no mode faster than 60 steps leaves an empty list. The rows that printed are usable. The original is unstable in every state at d=3. Uniform 0.25 has the widest margins but costs 75% of the approach speed. The per-joint scaling leaves slow modes (T 30-48) near 0.99, because the coupling between joints is strong. Since K is strongly coupled, a better-justified alternative is to detune by singular direction of the measured gain matrix: M = U·diag(min(1, Kc/σ))·Uᵀ applied to the seven arm rows. High-gain directions are reduced, and the nearly null task-motion direction keeps its speed. I will fix the bug, compare these designs, and inspect the eigenvalues of M·K for non-minimum-phase coupling. The outcome decides which kind of scaling is robust.

```python
def modes(k,S,d,g=1.0,tau=0.,kv=1.,ka=1.):
    Kq,Kv,Ka=[m[:,:7] for m in KK[k]]; Sm=(np.diag(S) if np.ndim(S)==1 else S)*g; out=[]
    for i in range(len(Kq)):
        ev=np.linalg.eigvals(loopmat(Sm@Kq[i],Sm@(kv*Kv[i]+tau*Kq[i]),Sm@(ka*Ka[i]),d)); per=np.where(np.abs(np.angle(ev))>1e-3,2*np.pi/np.maximum(np.abs(np.angle(ev)),1e-9),1e9)
        m=per<60
        if not m.any(): out.append((0.,np.inf)); continue
        z=ev[m]; j=np.argmax(np.abs(z)); out.append((abs(z[j]),per[m][j]))
    return np.array(out)
# singular-direction detuning from the mean K over phases (hold+reach)
Kmean=np.mean([KK[k][0][:,:7].mean(0) for k in phases],axis=0); U,sv,Vt=np.linalg.svd(Kmean); print('sv mean K',sv.round(1)); print('overlap V^T U diag',np.diag(Vt@U).round(2))
def Msv(Kc): return U@np.diag(np.minimum(1,Kc/sv))@U.T
for nm,k in [('reach45','reach45'),('hold300','hold300')]:
    K0=KK[k][0][:,:7].mean(0); print(nm,'eig K',np.sort_complex(np.linalg.eigvals(K0)).round(1),'\n   eig M13K',np.sort_complex(np.linalg.eigvals(Msv(13)@K0)).round(1),'\n   eig S13K',np.sort_complex(np.linalg.eigvals(np.diag(S_pj)@K0)).round(1),'\n   slow ratio M13',round(float(slow_M:=1.0),2))
def slowM(k,M):
    Kq=KK[k][0][:,:7].mean(0); Uu,s,Vv=np.linalg.svd(Kq); l=Uu[:,-1];t=vm[k]/np.linalg.norm(vm[k]); return (l@t)/(l@np.linalg.solve(M,t))
designs={'orig':np.ones(7),'uniform .37':np.full(7,.37),'uniform .25':np.full(7,.25),'perjoint13':S_pj,'perjoint10':S10,'Msv13':Msv(13),'Msv18':Msv(18),'Msv10':Msv(10),'Msv7':Msv(7),'.6*Msv13':.6*Msv(13)}
for nm,S in designs.items(): table(nm,S)
for nm in ['Msv13','Msv10']: print(nm,'slow ratio',[round(float(slowM(k,Msv(int(nm[3:])))),2) for k in ['reach20','reach45','near70']])
```