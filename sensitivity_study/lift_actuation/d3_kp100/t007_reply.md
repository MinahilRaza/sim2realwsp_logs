HYPOTHESIS: A pure constant 3-step (0.15 s) delay on all actions makes the high-gain arm feedback oscillate at a 10-16 step period. This knocks the grasp away and makes the gripper command swing for several steps, long enough to open, whereas in training it only flickers at the 2-step dither.

Target failures are mostly drops and re-grasp attempts. Episodes 1, 5, 9 and 12 lift the cube around t=110, then the gripper command swings to about −1 during arm oscillation and the cube falls. Over the 22 drop events the mean gripper command in the 8 steps before is −0.15, and the joint speed is 2.5 times the training level. In training, d=0 tolerates K up to roughly 1/(0.161·2θ)=34 per rad. With θ rising from 0.09 s to 0.24 s the tolerable gain falls to about 13 per rad, so the natural edit is to reduce the arm output gain, especially on the over-gained joints. I will compute that design rule per joint, the delayed-loop radius for a few named designs (uniform scale, per-joint scale, lead), and the predicted change in approach speed along the slow manifold. A design with radius below 1 at every phase that keeps speed would support the fix.

```python
phases={'reach20':(20,False),'reach45':(45,False),'near70':(70,False),'desc82':(82,False),'hold150':(150,True),'hold300':(300,True),'hold450':(450,True)}
succ=np.where(T['success']==1)[0][:24]
vm={}
for k,(t,h) in phases.items():
    vm[k]=T['obs'][succ][:,t-4:t+4,JV].mean((0,1)); 
    print(k,'mean v',vm[k],'ff action v/.161',(vm[k]/.161).round(2))
KK={}
for k,(t,h) in phases.items():
    b=T['obs'][succ,t]; KK[k]=gains(Wo,b,h)
# design rule: s_j = min(1, Kc/|Kjj|)
Kd=np.mean([np.abs(np.diagonal(KK[k][0][:,:7],axis1=1,axis2=2)).mean(0) for k in phases],axis=0)
print('mean |Kq_jj|',Kd.round(1)); Kc=1/(0.161*2*0.238); print('Kc target',round(Kc,1),' -> s_j',np.minimum(1,Kc/Kd).round(2))
S_pj=np.minimum(1,Kc/Kd)
def rad(k,S,tau,d,kv_keep=1.0):
    Kq,Kv,Ka=[m[:,:7] for m in KK[k]]; S=np.diag(S)
    return np.array([np.abs(np.linalg.eigvals(loopmat(S@Kq[i],S@(kv_keep*Kv[i]+tau*Kq[i]),S@(Ka[i]),d))).max() for i in range(len(Kq))])
def slow(k,S):
    Kq=KK[k][0][:,:7].mean(0); U,s,Vt=np.linalg.svd(Kq); l=U[:,-1];t=vm[k]/np.linalg.norm(vm[k]); return (l@t)/(l@(t/S))
D={'orig':(np.ones(7),0),'u0.5':(np.full(7,.5),0),'u0.37':(np.full(7,.37),0),'u0.25':(np.full(7,.25),0),'perjoint':(S_pj,0),'lead.15 only':(np.ones(7),.15),'u0.37+lead.1':(np.full(7,.37),.1),'u0.25+lead.15':(np.full(7,.25),.15),'perjoint+lead.1':(S_pj,.1)}
print('max radius over states: columns '+', '.join(phases)+' | d=3 then (d=0 max over all)')
for nm,(S,tau) in D.items():
    print('%-16s'%nm,[ (round(float(np.median(rad(k,S,tau,3))),3),round(float(rad(k,S,tau,3).max()),3)) for k in phases],'| d0',round(max(rad(k,S,tau,0).max() for k in phases),3),'slow speed ratio',[round(float(slow(k,S)),2) for k in ('reach20','reach45','near70')])
```