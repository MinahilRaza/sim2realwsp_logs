HYPOTHESIS: The target has a 3-step action delay and kp≈37.5 instead of 50. The policy's position feedback has a loop gain near 0.4–0.7 per step, about 3–5 times what a 4-step total lag tolerates, so joints 0, 2, 4 and 6 limit-cycle with saturated actions and the gripper command chatters.

The FK check validates the remembered DH parameters (max residual 0.16 mm), and the discrete plant from kp=50/37.5 reproduces the fitted coefficients. The linearised loop gives rho 1.09–1.23 in target with a period of 10–20 steps, at states where the train loop sits near 1.0. "kp only" gives about 1.0 (and 1.28 at one hold state), while "delay only" gives 1.11–1.29, so the delay is the main cause and the softer gains do little harm. Kq diagonals are large (−53, −10, −96, −25, −34, −26, −60 per rad) while Kv is small, so the loop is position-dominated with little lead.

Two physically motivated corrections follow. One is to lower how strongly the feedback acts by scaling W2 rows for the joints: the a=0 surface of each joint, i.e. its set point, does not move. The other is to give the policy anticipation: in W0, read q + τ·v (and the kinematic inputs derived from it) instead of q. Before designing, I will compare the observed oscillation period with the predicted one. I will also measure per-phase pre-clip outputs (to see which rows are saturated and by how much) and the eigenvalues of Kq over many train states per phase. As a reference for the gain, the SIMC rule for an integrator with total lag θ gives a loop gain of 1/(2θ) ≈ 0.12 per step. I will tabulate a few (g, τ) strengths on the linear model only.

```python
# 1) observed oscillation period in target (joint 0,2,4,6 velocities, free-space cruise & later)
def dom_period(x):
    x=x-x.mean(); P=np.abs(np.fft.rfft(x*np.hanning(len(x)),512))**2; fr=np.fft.rfftfreq(512); b=fr>0.02
    return 1/fr[b][np.argmax(P[b])]
for T0,T1 in [(20,84),(150,278),(300,428)]:
    print('target dominant period',T0,T1,[round(float(np.median([dom_period(OGa[e,T0:T1,31+j]) for e in range(20)])),1) for j in range(7)],
          ' train',[round(float(np.median([dom_period(OTa[e,T0:T1,31+j]) for e in idx])),1) for j in range(7)])
# 2) phases from train states
d_tr=np.linalg.norm(OTa[:,:,F['gripper_to_cube_pos']],axis=2); fw=OTa[:,:,56]-OTa[:,:,57]; cz=OTa[:,:,2]
def phase(o,):
    d=np.linalg.norm(o[F['gripper_to_cube_pos']]); w=o[56]-o[57]
    return 'grasped' if (w<0.05 and d<0.03) else ('near' if d<0.05 else 'reach')
rng=np.random.RandomState(1)
st=[(e,t) for e in range(0,100,2) for t in [15,30,45,60,70,78,84,88,92,100,120,160,240,340,460]]
ph=[phase(OTa[e,t]) for e,t in st]; print(pd.Series(ph).value_counts().to_dict())
outs=np.array([np.asarray(policy_forward(W,OTa[e,t][None])[-1]).reshape(-1) for e,t in st])
for p in ['reach','near','grasped']:
    m=np.array(ph)==p; print(p,'pre-clip out mean',outs[m].mean(0).round(2),'|out| median',np.median(np.abs(outs[m]),0).round(2),'frac sat',(np.abs(outs[m])>1).mean(0).round(2))
# 3) Kq eigenvalues per phase (diag / spectrum)
KQ={p:[] for p in ['reach','near','grasped']}; KV={p:[] for p in KQ}; cache=[]
for (e,t),p in zip(st,ph):
    o=OTa[e,t]; K,out=polJ(W,o); D=dobs_dq(o,p=='grasped'); cache.append((K,out,D,p))
    KQ[p].append(K[:7]@D); KV[p].append(K[:7,F['joint_vel']])
for p in KQ:
    M=np.array(KQ[p]); print(p,'n',len(M),'median diag Kq',np.median(np.diagonal(M,axis1=1,axis2=2),0).round(0),'median diag Kv',np.median(np.diagonal(np.array(KV[p]),axis1=1,axis2=2),0).round(1),
      'median sv of 0.0069*Kq',np.median([np.linalg.svd(0.0069*m)[1] for m in M],0).round(2),' |eig|max*0.0069 p50/p90',np.percentile([np.abs(np.linalg.eigvals(0.0069*m)).max() for m in M],[50,90]).round(2))
# 4) loop rho with row scale g (joints), lead tau (q+tau*v), acc-gain scale ga ; saturation mask recomputed with g
def rho(K,out,D,g,tau,ga=1.0,kp=37.5,delay=3):
    Kq=K[:7]@D; Kv=K[:7,F['joint_vel']]+tau*Kq; Ka=ga*K[:7,F['joint_acc']]
    m=(np.abs(g*out[:7])<1).astype(float)[:,None]
    K2=np.zeros((7,60)); ba,bv=plant(kp); Kk=np.hstack([Kq,Kv,Ka])*g*m
    As=np.zeros((21,21)); As[:7,:7]=np.eye(7); As[:7,7:14]=bv[0]*np.eye(7); As[7:14,7:14]=bv[1]*np.eye(7); As[14:,7:14]=bv[2]*np.eye(7)
    Bs=np.zeros((21,7)); Bs[:7]=ba[0]*np.eye(7); Bs[7:14]=ba[1]*np.eye(7); Bs[14:]=ba[2]*np.eye(7)
    if delay==0: return np.abs(np.linalg.eigvals(As+Bs@Kk)).max()
    N=21+7*delay; A_=np.zeros((N,N)); A_[:21,:21]=As; A_[:21,21:28]=Bs
    for i in range(delay-1): A_[21+7*i:28+7*i,28+7*i:35+7*i]=np.eye(7)
    A_[21+7*(delay-1):,:21]=Kk
    return np.abs(np.linalg.eigvals(A_)).max()
tab=[]
for g in [1,0.5,0.3,0.2]:
    for tau in [0,0.1,0.2]:
        for p in KQ:
            r=[rho(*c[:3],g,tau) for c in cache if c[3]==p]
            tab.append((g,tau,p,round(np.median(r),3),round(np.percentile(r,90),3)))
print(pd.DataFrame(tab,columns=['g','tau','phase','rho50','rho90']).pivot_table(index=['g','tau'],columns='phase',values=['rho50','rho90']).to_string())
print('train ref (delay 0, kp50, g=1,tau=0):',{p:np.median([rho(*c[:3],1,0,1,50.,0) for c in cache if c[3]==p]).round(3) for p in KQ})
```