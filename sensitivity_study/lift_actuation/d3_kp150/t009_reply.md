HYPOTHESIS: A constant 3-step action delay plus a 1.5 times stiffer arm controller (kp about 75) destabilises a policy whose joint feedback is nearly bang-bang (gains up to 115 per rad), turning its one-step chatter into a large slow limit cycle.

The single-mode table shows that the delayed plant is best damped at a joint gain of about 12-15 per rad with a lead of 0.05-0.1 s, and unstable above about 38. The lead the policy already has (0.05-0.1 s) is close to optimal, so adding a predictor buys little and at high gain makes things worse (k=40: 0.97 at lead 0.05, 1.10 at 0.2). The main fix must therefore cut the gain of the stiff modes by about 4-8 times. A uniform cut also slows the slow approach and lift modes, while a mode-selective cut keeps them fast but adds a tracking offset in the stiff directions. I will compare both on the recorded training flow, using spectral radius in the target plant and the quasi-static tracking offset (in mm at the gripper) at the recorded training speed and at reduced speed. A good candidate has radius below about 0.95 in almost all states with an offset of about a centimetre or less near the cube.

```python
Kall=np.concatenate([KS[p][0] for p in KS]); Kpool=np.mean([KS[p][0].mean(0) for p in KS],0)
lam,V=np.linalg.eig(Kpool); Wi=np.linalg.inv(V)
print('pooled K eig',np.round(lam,2)); print('cond V',np.linalg.cond(V))
def S_modal(kstar,sslow,Kp=Kpool):
    lam,V=np.linalg.eig(Kp); s=np.minimum(sslow,kstar/np.abs(lam)); return (V@np.diag(s)@np.linalg.inv(V)).real, s
def rho_tab(Smat,n=40,kp=75,d=3):
    out={}
    for nm,dd in (('tr',tr),('te',te)):
        for ph in ('approach','near','lifted'):
            r=[]
            for o,g,_ in states(dd,ph,n,5):
                K,Kv,Ka=gains(W,o,g,False); r.append(rho(closed(Smat@K,Smat@Kv,Smat@Ka,kp,d)))
            out[nm+' '+ph]=(round(np.median(r),3),round(np.percentile(r,90),3),round(max(r),3))
    return out
def offset(Smat,speed,ts=((30,50),(70,85),(85,95))):
    # quasi-static offset needed so that S*y(q+delta)=u'  (speed scaled), 7-dim and gripper displacement
    res=[]
    for t0,t1 in ts:
        D=[]
        for i in range(0,100,5):
            u=(tr['obs'][i,t1,10:17].astype(float)-tr['obs'][i,t0,10:17])/((t1-t0)*.05)/.192*speed  # command needed in target plant
            o=tr['obs'][i,(t0+t1)//2]; K=jac_dirs(W,o,obs_tangent(o,False),1e-3)[:7]
            y=pre_out(W,tr['obs'][i,t0:t1].astype(float)).mean(0)[:7]
            dl=np.linalg.lstsq(K,np.linalg.solve(Smat,u)-y,rcond=1e-2)[0]
            Jp,_=jac(o[10:17]); D.append(np.r_[Jp@dl*1e3,np.linalg.norm(dl)])
        res.append(np.round(np.median(D,0),2).tolist())
    return res
cands={'uniform .15':(0.15*np.eye(7),.15/.84*1),'uniform .25':(.25*np.eye(7),.3)}
for ks_,ss in ((13,.84),(13,.5),(13,.35),(20,.5)):
    Sm,sv=S_modal(ks_,ss); cands[f'modal k*={ks_} slow={ss}']=(Sm,ss); print('modal',ks_,ss,'s=',np.round(sv,3)); 
for k_,(Sm,sp) in cands.items():
    print(k_,'\n   rho (med,p90,max)',rho_tab(Sm)); print('   offset [x,y,z mm, |dq|] at 30-50,70-85,85-95:',offset(Sm,sp))
print(np.round(S_modal(13,.5)[0],2))
# predictor alone (uniform/no gain change)
def rho_pred(Smat,tau,n=30):
    out={}
    for ph in ('approach','near','lifted'):
        r=[]
        for o,g,_ in states(tr,ph,n,5):
            K,Kv,Ka=gains(W,o,g,False); r.append(rho(closed(Smat@K,Smat@(Kv+tau*K),Smat@Ka,75,3)))
        out[ph]=(round(np.median(r),3),round(np.percentile(r,90),3))
    return out
for tau in (.1,.2): print('predictor only tau',tau,rho_pred(np.eye(7),tau))
for tau in (.1,): print('uniform .15 + pred',tau,rho_pred(.15*np.eye(7),tau)); print('modal 13/.5 + pred',tau,rho_pred(S_modal(13,.5)[0],tau))
```