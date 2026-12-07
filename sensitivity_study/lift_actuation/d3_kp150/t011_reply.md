HYPOTHESIS: A constant 3-step action delay plus a 1.5 times stiffer arm controller (kp about 75) destabilises a policy whose joint feedback is nearly bang-bang, producing a large limit cycle that shakes the arm and, through the velocity inputs, flips the gripper command.

Plain per-joint row scaling is as stable as the modal version. Row 13/.35 has a radius of at most 0.99 in the near phase and 0.99 in the lifted training states, and it stretches the approach by only 1.3-2 times and the lift by about 2 times; uniform 0.15 would stretch them 3-5 times. The gripper flips are driven by velocity: with zero velocity and acceleration inputs, no training lifted state and only 9% of target lifted states command opening (19% and 27% as recorded). Next I check three things the linear table cannot show: the oscillatory margin alone with variations (delay 2-5, kp 50-100), whether the flow keeps its direction when the states are smooth and slower (velocities scaled, accelerations zero), and where the smooth hold equilibrium sits (z must stay above 0.84). I will discard candidates whose smooth progress stalls or whose equilibrium drops.

```python
def rho_osc(S):
    ev=np.linalg.eigvals(S); c=ev[np.abs(ev.imag)>0.02]; return np.abs(c).max() if len(c) else 0.0
def robust(Sm,n=25):
    out={}
    for kp,d in ((75,3),(75,4),(75,5),(100,3),(50,3)):
        r=[]
        for ph in ('near','lifted'):
            for o,g,_ in states(tr,ph,n,7):
                K,Kv,Ka=gains(W,o,g,False); r.append(rho_osc(closed(Sm@K,Sm@Kv,Sm@Ka,kp,d)))
        out[(kp,d)]=(round(float(np.median(r)),3),round(float(np.percentile(r,90)),3),round(float(max(r)),3))
    return out
cands={'uniform .25':.25*np.eye(7),'uniform .15':.15*np.eye(7),'row 13/.35':Drow(13,.35),'row 10/.35':Drow(10,.35),'row 10/.25':Drow(10,.25)}
for k_,Sm in cands.items(): print(k_,np.round(np.diag(Sm),2),robust(Sm))
def smooth(o,w=3):
    k=np.ones(2*w+1)/(2*w+1); s_=np.apply_along_axis(lambda x:np.convolve(x,k,'valid'),0,o); return s_
def smooth_flow(Sm,mode,eps=range(0,100,2),vscale=None):
    spd=[];cosv=[];a7=[]
    for i in eps:
        su=tr['is_success'][i]
        if not su.any(): continue
        f=int(np.argmax(su))
        a0,a1={'appr':(8,60),'late':(60,82),'near':(f-28,f-12),'lift':(f-12,f+4)}[mode]
        o=smooth(tr['obs'][i,a0-3:a1+3].astype(float)); v=o[:,31:38].copy()
        x=o.copy(); x[:,38:45]=0; x[:,31:38]=v*vscale
        y=pre_out(W,x); u=np.clip(y[:,:7]@Sm.T,-1,1)*.192
        spd.append(np.median((u*v).sum(1)/(v*v).sum(1))); cosv.append(np.median((u*v).sum(1)/np.linalg.norm(u,axis=1)/np.linalg.norm(v,axis=1))); a7.append(y[:,7].mean())
    return np.round(np.percentile(spd,[10,50,90]),2),'cos',np.round(np.percentile(cosv,[10,50,90]),2),'a7',np.round(np.mean(a7),2)
for k_,Sm,vs in (('orig',np.eye(7),1),('uniform .25',.25*np.eye(7),.45),('row 13/.35',Drow(13,.35),.6),('row 10/.25',Drow(10,.25),.5)):
    for m in ('appr','late','near','lift'): print(k_,m,'speed ratio',*smooth_flow(Sm,m,vscale=vs))
# smooth hold equilibrium: shift delta=-K^-1 y(oavg)
def equil(d,eps,t0,t1,need=0.9):
    R=[]
    for i in eps:
        if d['is_success'][i,t0:t1].mean()<need: continue
        o=d['obs'][i,t0:t1].astype(float).mean(0); o[31:45]=0; o[58:60]=0
        y=pre_out(W,o[None])[0]; K=jac_dirs(W,o,obs_tangent(o,True),1e-3)[:7]; dl=-np.linalg.lstsq(K,y[:7],rcond=2e-2)[0]; Jp,_=jac(o[10:17])
        R.append(np.r_[np.abs(y[:7]).mean(),y[7],Jp@dl*1e3,np.linalg.norm(dl),o[2]])
    return np.array(R)
for n,d,eps in (('train',tr,range(100)),('target',te,range(20))):
    R=np.concatenate([equil(d,eps,t0,t0+15) for t0 in (150,200,300,450)]); print(n,'hold n',len(R),'|y|',R[:,0].mean().round(2),'a7 min/mean',R[:,1].min().round(2),R[:,1].mean().round(2),'eef shift mm med',np.median(R[:,2:5],0).round(1),'p10',np.percentile(R[:,2:5],10,0).round(1),'|dq|',np.median(R[:,5]).round(3),'cube z',R[:,6].mean().round(4))
```