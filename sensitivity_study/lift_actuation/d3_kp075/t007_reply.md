HYPOTHESIS: The target has a 3-step action delay and 0.75× joint stiffness. The lateral joint group (0, 2, 4, 6) has position-loop gains of 0.6–1.1 per step, against an ultimate gain of about 0.35 at this delay, so it limit-cycles (observed period 12–18 steps) and drags the gripper command with it.

The observed target oscillation period (12–18 steps) matches the linear prediction (10–15 steps), while matched train episodes show none. The gain table rules out a pure lead: adding q+τv increases rho at g=0.5 and above (and at g=0.3 for τ=0.2), because the policy already carries about 0.1 s of lead in Kv/Kq. Lowering the gain to g≈0.2–0.3 gives rho<1 in near and grasped, and 1.000 in reach, where rho=1 comes from saturated joints acting as plain integrators. Reach outputs are strongly saturated on joint 1 (2.27) and joint 3 (1.16), so those rows carry the descent and the payload-holding bias (a1≈−0.22 while holding). Scaling them down would slow the descent and let the held cube sag towards the 0.84 m threshold.

I therefore need to split the analysis by joint group. I will compute the loop rho with separate scales for the lateral group (0,2,4,6) and the in-plane group (1,3,5) at cached states, the eigenvalues and eigenvectors of Kq per group, the coupling between groups, and the train steady-state hold outputs. If the in-plane block is already near the safe loop gain, I can leave it at g≈0.6–1 and only scale the lateral rows.

```python
LAT=[0,2,4,6]; INP=[1,3,5]
def rhov(K,out,D,gvec,tau=0.0,gv=1.0,ga=1.0,kp=37.5,delay=3,satmask=True,block=None):
    Kq=K[:7]@D; Kv=gv*K[:7,F['joint_vel']]+tau*Kq; Ka=ga*K[:7,F['joint_acc']]
    G=np.diag(gvec)
    if satmask: G=np.diag(gvec*(np.abs(gvec*out[:7])<1))
    Kk=[G@Kq,G@Kv,G@Ka]
    if block is not None:
        ix=np.ix_(block,block); Kk=[M[ix] for M in Kk]
    n=Kk[0].shape[0]; ba,bv=plant(kp); I=np.eye(n)
    As=np.zeros((3*n,3*n)); As[:n,:n]=I; As[:n,n:2*n]=bv[0]*I; As[n:2*n,n:2*n]=bv[1]*I; As[2*n:,n:2*n]=bv[2]*I
    Bs=np.vstack([ba[0]*I,ba[1]*I,ba[2]*I]); Kf=np.hstack(Kk)
    if delay==0: return np.abs(np.linalg.eigvals(As+Bs@Kf)).max()
    N=3*n+n*delay; A_=np.zeros((N,N)); A_[:3*n,:3*n]=As; A_[:3*n,3*n:4*n]=Bs
    for i in range(delay-1): A_[3*n+n*i:4*n+n*i,4*n+n*i:5*n+n*i]=I
    A_[3*n+n*(delay-1):,:3*n]=Kf
    return np.abs(np.linalg.eigvals(A_)).max()
for p in KQ:
    M=np.array(KQ[p]); 
    el=[np.abs(np.linalg.eigvals(0.0069*m[np.ix_(LAT,LAT)])) for m in M]; ei=[np.abs(np.linalg.eigvals(0.0069*m[np.ix_(INP,INP)])) for m in M]
    print(p,'|eig| lateral block p50',np.median([np.sort(x)[::-1] for x in el],0).round(2),'in-plane p50',np.median([np.sort(x)[::-1] for x in ei],0).round(2),
      'median Kq inplane block\n',np.median(M,0)[np.ix_(INP,INP)].round(0),'\n median Kq lateral\n',np.median(M,0)[np.ix_(LAT,LAT)].round(0),'\n cross (lat<-inp)',np.median(M,0)[np.ix_(LAT,INP)].round(0).tolist())
print('rho with separate scales (target plant)')
rows=[]
for gl,gi in [(1,1),(0.5,1),(0.3,1),(0.2,1),(0.3,0.5),(0.2,0.5),(0.3,0.3)]:
    gv_=np.ones(7); gv_[LAT]=gl; gv_[INP]=gi
    for p in KQ:
        cs=[c for c in cache if c[3]==p]
        r=[rhov(*c[:3],gv_) for c in cs]; rl=[rhov(*c[:3],gv_,block=LAT) for c in cs]; ri=[rhov(*c[:3],gv_,block=INP) for c in cs]
        rows.append((gl,gi,p)+tuple(np.round(x,3) for x in (np.median(r),np.percentile(r,90),np.percentile(rl,90),np.percentile(ri,90))))
print(pd.DataFrame(rows,columns=['g_lat','g_inp','phase','rho50','rho90','lat90','inp90']).to_string())
# hold behaviour: steady outputs per joint in train hold (grasped, last 300 steps of successful episodes)
m=(tr['success'])
oH=OTa[m][:,250:500].reshape(-1,60)[::25]; outH=np.array([np.asarray(policy_forward(W,o[None])[-1]).reshape(-1) for o in oH])
print('train hold pre-clip mean',outH.mean(0).round(2),'std',outH.std(0).round(2),'; a std between-step (chatter)',np.abs(np.diff(ATa[m][:,250:500,:],axis=1)).mean((0,1)).round(2))
```