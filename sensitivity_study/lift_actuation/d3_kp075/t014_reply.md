HYPOTHESIS: The delay makes the joints oscillate slowly, above all the lateral group (0,2,4,6). The gripper row reads joint velocity and acceleration, which are noisy under this oscillation, so a7 is driven to "open" for 5 or more steps and the cube is dropped. In-plane motion adds a smaller share.

The decomposition is informative. Smoothing the lateral joints alone removes 31 of 44 long opening runs (44 → 13), in-plane smoothing removes 9 (44 → 35), and smoothing all joints removes 39 (44 → 5) and cuts a7<0 from 21.9% to 2.5% of lifted steps. So the two groups together account for nearly all of it, lateral first, and in-plane motion is a secondary contributor. The hold states themselves are close to train (median eef z 0.8647 vs 0.8627, fw 0.0415 vs 0.0416), so a7 is not reacting to a new region of state; in target the mean a7 at narrow finger widths is even lower (0.16 vs 0.64 in the 0.030–0.038 bin), with that bin's wide spread and small counts as caveats. The gripper row is most sensitive to joint_vel (0.71) and joint_acc (0.73) in std units at lifted target states; both are derivative readings that are stale by 3 steps here, which suggests an input-side fix (scale those columns of W0, preserving the v=0/acc=0 response by correcting b0). I now test this on recorded states: run counts of a7 when the acc columns are scaled (and velocity), with the same W0 edit also entering the loop analysis. If acc scaling is free of loop damage and removes the long runs, it is a second, fundamentally different candidate from the lateral W2 scale.

```python
# zero-point of derivative inputs: keep response at v=0, acc=0 (raw), scale deviation by c
vs, accs = F['joint_vel'], F['joint_acc']
def W_scaled(gl=1.0,gi=1.0,cv=1.0,ca=1.0,cv_only=None):
    Wn=dict(W); W0n=W0_=np.asarray(W['W0'],float).copy(); b0n=np.asarray(W['b0'],float).copy()
    for s,c in [(vs,cv),(accs,ca)]:
        m=mean[s]; sd=std[s]
        b0n+=(W0_[:,s]*(c-1)*(m/sd)[None,:]).sum(1); W0n[:,s]=W0_[:,s]*c
    # v'=c v  => x' = (c v - m)/s = c*x + (c-1) m/s  -> b0 shift of W0[:,s]*(c-1)*m/s
    W2n=np.asarray(W['W2'],float).copy(); b2n=np.asarray(W['b2'],float).copy()
    W2n[LAT]*=gl; b2n[LAT]*=gl; W2n[INP]*=gi; b2n[INP]*=gi
    Wn['W0']=W0n.astype(W['W0'].dtype); Wn['b0']=b0n.astype(W['b0'].dtype); Wn['W2']=W2n.astype(W['W2'].dtype); Wn['b2']=b2n.astype(W['b2'].dtype)
    return Wn
def a7_of_W(Wx): return np.asarray(policy_forward(Wx,OGa.reshape(-1,60))[-1],float).reshape(20,500,8)[:,:,7]
print('sanity: unscaled W reproduces a7:',np.abs(a7_of_W(W)-a_raw).max())
print('recorded-state a7 (target): fraction<0 on lifted steps, long opening runs >=5, reach fraction a7>0 (t 20-80)')
for nm,kw in [('orig',{}),('acc x0.5',dict(ca=0.5)),('acc x0',dict(ca=0.0)),('vel x0.5',dict(cv=0.5)),('acc x0 vel x0.5',dict(ca=0.0,cv=0.5))]:
    a_=a7_of_W(W_scaled(**kw)); print(' %-18s %.3f  %d   reach>0 %.3f'%(nm,(a_[ls]<0).mean(),longruns(a_,ls),(a_[:,20:80]>0).mean()))
# loop check: rho with acc/vel scaling, target & train plants (same analytic loop, columns scaled via Kv,Ka)
def rho_full(K,out,D,gl,gi,cv,ca,kp,delay):
    Kq=K[:7]@D; Kv=cv*K[:7,vs]; Ka=ca*K[:7,accs]; g=np.ones(7); g[LAT]=gl; g[INP]=gi
    G=np.diag(g*(np.abs(g*out[:7])<1)); ba,bv=plant(kp); I=np.eye(7); As=np.zeros((21,21)); As[:7,:7]=I; As[:7,7:14]=bv[0]*I; As[7:14,7:14]=bv[1]*I; As[14:,7:14]=bv[2]*I
    Bs=np.vstack([ba[0]*I,ba[1]*I,ba[2]*I]); Kf=np.hstack([G@Kq,G@Kv,G@Ka])
    if delay==0: return np.abs(np.linalg.eigvals(As+Bs@Kf)).max()
    N=21+7*delay; A_=np.zeros((N,N)); A_[:21,:21]=As; A_[:21,21:28]=Bs
    for i in range(delay-1): A_[21+7*i:28+7*i,28+7*i:35+7*i]=I
    A_[21+7*(delay-1):,:21]=Kf
    return np.abs(np.linalg.eigvals(A_)).max()
rows=[]
for gl,gi,cv,ca in [(1,1,1,1),(0.25,1,1,1),(0.25,1,1,0.5),(0.25,1,1,0.0),(0.25,1,0.5,0.0),(0.25,0.7,1,0.0)]:
    for p in KQ:
        cs=[c for c in cache if c[3]==p]
        rt=[rho_full(*c[:3],gl,gi,cv,ca,37.5,3) for c in cs]; rr_=[rho_full(*c[:3],gl,gi,cv,ca,50.0,0) for c in cs]
        rows.append((gl,gi,cv,ca,p)+tuple(round(x,3) for x in (np.median(rt),np.percentile(rt,90),np.median(rr_),np.percentile(rr_,90))))
print(pd.DataFrame(rows,columns=['g_lat','g_inp','cv','ca','phase','tgt50','tgt90','train50','train90']).to_string())
# train-state check: does the acc-scaled policy keep a7 sign in reach/hold of train rollouts (no change where wanted)?
for nm,kw in [('acc x0',dict(ca=0.0)),('acc x0.5',dict(ca=0.5))]:
    Wt=W_scaled(**kw); o=OTa[:40].reshape(-1,60); a0=np.asarray(policy_forward(W,o)[-1],float)[:,7]; a1=np.asarray(policy_forward(Wt,o)[-1],float)[:,7]
    print(nm,'train a7 sign agreement',((a0>0)==(a1>0)).mean().round(4),' lateral action |diff| mean',np.abs(np.asarray(policy_forward(Wt,o)[-1],float)[:,LAT]-np.asarray(policy_forward(W,o)[-1],float)[:,LAT]).mean().round(3))
```