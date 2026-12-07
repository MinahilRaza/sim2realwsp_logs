HYPOTHESIS: The policy drives the arm through a high-gain, instantaneous joint-velocity feedback. With the 2-step delay and the 1.2-1.4x stronger arm response, that loop becomes a limit cycle with a period of about 7 steps, which spoils approach and grasp.

The test passed on period: 7.1 steps predicted for delay+gain, 7.5 observed in joints 0, 2 and 5 (12 in joints 4 and 6). Both changes contribute. On train states the radius is 1.158 with delay alone and 1.274 with delay+gain, and dropping joint_vel lowers the latter most (to 1.147). Two cautions: no single removal brings the radius below 1, and the same linear model calls the healthy training loop unstable (74% of states, period 2.3). Training does show a small period-2 chatter, so a radius above 1 means a limit cycle and does not by itself mean failure.

Reading K_v as a velocity servo gives a closed-form edit. Scale the joint_vel (and joint_acc) columns of W0 by alpha, re-centred at zero velocity through b0. Then restore the intended steady velocity with S = rho (I - (1-alpha) Kv G_tr)^-1 on W2/b2 rows 0-6, rho = G_tr/G_tg. Before saving anything I check three things at four fixed strengths: that Kv is consistent across states, that edited actions on all 100 train episodes match rho times the chatter-averaged original action with the gripper sign kept, and that the loop calms down. A large Kv spread or poor action agreement would refute this form.

```python
G_tr=P_tr[1]/(1-P_tr[0]); G_tg=P_tg[1]/(1-P_tg[0]); rho=G_tr/G_tg
print('DC gain rad/s per unit: train %.4f target %.4f rho %.3f'%(G_tr,G_tg,rho))
rng=np.random.default_rng(0)
def sample(o,n,lo,hi):
    E=rng.integers(0,o.shape[0],n); T=rng.integers(lo,hi,n); return o[E,T]
groups={'train reach t5-75':sample(tro,150,5,75),'train grasp t75-110':sample(tro,150,75,110),'train late t110-400':sample(tro,150,110,400),'target reach t5-65':sample(tgo,150,5,65),'target grasp t65-110':sample(tgo,150,65,110)}
KV={}
for nm,SS in groups.items():
    J=np.array([fdjac(s)[:7] for s in SS]); Kv=J[:,:,31:38]; Ka=J[:,:,38:45]; KV[nm]=Kv
    print('%-22s Kv diag mean %s std %s | offdiag rms %.2f | Ka diag mean %s'%(nm,np.round(Kv.mean(0).diagonal(),1),np.round(Kv.std(0).diagonal(),1),np.sqrt(((Kv.mean(0)-np.diag(Kv.mean(0).diagonal()))**2).mean()),np.round(Ka.mean(0).diagonal(),2)))
Kbar=np.concatenate([KV[k] for k in groups if k.startswith('train')]).mean(0)   # train states only: the policy's own velocity gain
print('Kbar*G_tr diag', np.round(Kbar.diagonal()*G_tr,2))
mn=mean; V=slice(31,38); AC=slice(38,45)
def build(av,aa,comp=True):
    N={k:W[k].astype(float).copy() for k in NAMES}
    N['b0']=N['b0']+W['W0'][:,V]@((av-1)*mn[V]/std[V])+W['W0'][:,AC]@((aa-1)*mn[AC]/std[AC])
    N['W0'][:,V]*=av; N['W0'][:,AC]*=aa
    if comp:
        Smat=rho*np.linalg.inv(np.eye(7)-(1-av)*Kbar*G_tr)
        N['W2'][:7]=Smat@W['W2'][:7]; N['b2'][:7]=Smat@W['b2'][:7]
    return N
# offline check 1: edited action on recorded train obs vs rho * chatter-averaged original action (mean of 5 steps), all 100 episodes
def smooth(a,k=2):
    c=np.stack([a[:,k+i:a.shape[1]-k+i] for i in range(-k,k+1)]).mean(0); return c
refT=smooth(tr['actions'].astype(float)); idx=slice(2,498)
def check(N,tag):
    raw=policy_forward(N,tro.reshape(-1,60))[5].reshape(100,500,8); a=np.clip(raw,-1,1)
    out=[]
    for lo,hi in ((0,75),(75,110),(110,498)):
        s=slice(max(lo,2),hi); r=refT[:,max(lo,2)-2:hi-2]
        e=a[:,s,:7]-np.clip(rho*r[...,:7],-1,1); out.append(np.sqrt((e**2).mean()))
    g=(np.sign(a[...,7])==np.sign(tr['actions'][...,7])).mean((0,1))
    hf=lambda X:(np.abs(np.diff(X[:,5:75,:7],axis=1)).mean())
    at=np.clip(policy_forward(N,tgo.reshape(-1,60))[5].reshape(20,500,8),-1,1)
    print('%-28s rms err vs rho*intended: reach %.3f grasp %.3f late %.3f | gripper sign agree %.3f | action step-change target reach %.3f (train reach %.3f)'%(tag,*out,g,hf(at),hf(a)))
check({k:W[k].astype(float) for k in NAMES},'original'); 
for av,aa in ((1,1),(0.5,0.5),(0.25,0.25),(0.0,0.0)): check(build(av,aa),'alpha_v=%.2f alpha_a=%.2f comp'%(av,aa))
check(build(0.25,0.25,False),'0.25,0.25 no comp')
# offline check 2: closed loop with the edited W (target plant+delay), reusing gains() on W
Wsave=W
def rep2(tag,N):
    global W
    W=N
    for nm,SS in (('train states',St),('target states',S)):
        r=np.array([closed(s,P_tg,2) for s in SS]); r0=np.array([closed(s,P_tr,0) for s in SS])
        print('%-26s %s: target plant+delay radius median %.3f p90 %.3f frac>1 %.2f | train plant, no delay median %.3f frac>1 %.2f'%(tag,nm,np.median(r[:,0]),np.quantile(r[:,0],.9),(r[:,0]>1).mean(),np.median(r0[:,0]),(r0[:,0]>1).mean()))
    W=Wsave
rep2('original',W)
for av,aa in ((0.5,0.5),(0.25,0.25),(0.0,0.0)): rep2('alpha %.2f comp'%av,build(av,aa))
rep2('alpha 0.25 no comp',build(0.25,0.25,False))
```