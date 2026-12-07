HYPOTHESIS: A 3-step (150 ms) action delay plus a 1.22 times stronger arm response destabilise the policy's feedback loop (a limit cycle near 1.3 Hz). In the hold phase the resulting joint velocity and acceleration drag a7 negative and the cube is lost. The cure is to lower the loop gain of the arm rows.

With joint_acc included, the closed-loop radius on the target plant falls with s: hold 1.19 (s = 1), 1.15 (0.82), 1.09 (0.6), 1.02 (0.45), 0.98 (0.3). Approach is about 1.00 from s = 0.45 down. The same model gives a radius of 1.025 for the training plant in hold at s = 1, which would be the training 10 Hz chatter. So far the model is only a proxy, so before trusting it I must validate it: the frequency of its leading unstable eigenvalue should match the measured oscillation, 1.1 to 1.4 Hz in the target and about 10 Hz in training. I also check two side effects of a lower gain: a hold offset (a steady action needed under load becomes a larger position error, and the training hold height of 0.852 has only 12 mm of margin) and whether the policy's action direction survives slower motion (velocity and acceleration scaled by s*1.22).

```python
def lead(W,ob,C,AC,delay):
    Kq,Kv,Ka=gainK3(W,ob); r=[];f=[]
    for i in range(len(ob)):
        w=np.linalg.eigvals(closed3(Kq[i],Kv[i],Ka[i],C,AC,delay)); w=w[np.abs(np.abs(w)-1)>1e-6] if len(w) else w
        l=w[np.argmax(np.abs(w))]; r.append(abs(l)); f.append(abs(np.angle(l))/(2*np.pi*0.05))
    return np.array(r),np.array(f)
for nm,ob,C_,AC,d in (('target hold',obH,ctg,acc_tg,3),('target app',obA,ctg,acc_tg,3),('target own states',sets['tg approach'][::2],ctg,acc_tg,3),('train hold',obH,ctr,acc_tr,0)):
    r,f=lead(P,ob,C_,AC,d); print(nm,'predicted lead freq Hz: median',np.round(np.median(f),2),'IQR',np.round(np.percentile(f,[25,75]),2),'radius',np.round(np.median(r),3))
def measured(d,eps,t0,t1):
    x=d[eps][:,t0:t1,31:38]; x=x-x.mean(1,keepdims=True); p=(np.abs(rfft(x,axis=1))**2).mean((0,2)); fr=rfftfreq(t1-t0,0.05); return round(float(fr[1:][np.argmax(p[1:])]),2),round(float((p[1:]*fr[1:]).sum()/p[1:].sum()),2)
print('measured joint-vel peak/centroid Hz: target 30-90',measured(tg['obs'],list(range(20)),30,90),'target 150-450',measured(tg['obs'],list(range(20)),150,450),'train 150-450',measured(tr['obs'],idx,150,450))
# mean hold action in training, by joint, and as function of z margin
mh=tr['is_success'][:,:].astype(bool); ah=np.concatenate([tr['actions'][i][200:499][mh[i][200:499]] for i in range(100)])
print('train hold mean action per joint',np.round(ah.mean(0),3),'std',np.round(ah.std(0),3)); print('train hold cube z mean',np.round(np.concatenate([tr['obs'][i][200:499,2][mh[i][200:499]] for i in range(100)]).mean(),4))
Kq,Kv,Ka=gainK3(P,obH); Jz=J[2]
for s in (0.6,0.45,0.35):
    dz=[]
    for i in range(len(obH)):
        dq=np.linalg.lstsq(Kq[i],ah.mean(0)[:7]*(1/s-1),rcond=1e-2)[0]; dz.append(Jz@dq)
    print('s',s,'predicted hold height shift (m)',np.round(np.mean(dz),4),'+-',np.round(np.std(dz),4))
# action direction under slowed states (approach phase of training)
X=tr['obs'][idx][:,20:100:8].reshape(-1,60); raw=lambda W,X: np.array(policy_forward(W,X)[5])
r0=raw(P,X)
for sc in (0.75,0.55,0.43):
    Z=X.copy(); Z[:,31:45]=om[31:45]+(X[:,31:45]-om[31:45])*sc; r1=raw(P,Z); c=(r0[:,:7]*r1[:,:7]).sum(1)/np.linalg.norm(r0[:,:7],axis=1)/np.linalg.norm(r1[:,:7],axis=1)
    print('slow-down',sc,'cos(arm action) median',np.round(np.median(c),3),'5th pct',np.round(np.percentile(c,5),3),'norm ratio',np.round(np.median(np.linalg.norm(r1[:,:7],axis=1)/np.linalg.norm(r0[:,:7],axis=1)),2),'a7 sign change',np.round((np.sign(r1[:,7])!=np.sign(r0[:,7])).mean(),3))
```

I will use this to set s.