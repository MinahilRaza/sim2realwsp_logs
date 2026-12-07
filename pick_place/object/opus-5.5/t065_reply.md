HYPOTHESIS: The carton is about 3.6 cm shorter. The policy's approach is tuned to the training carton's top (descent and close timing from proprioception and dynamics), so in about half of target initial states the fingers first close above the shorter carton's top.

The release analysis separates the two fixes. F1 (gripper-output shift) also advances the release: at −1.0, 26% of training episodes release more than 5 steps earlier; at −1.5, 52%. F2 (perceived hand height) leaves release timing nearly unchanged (median −1 step, 0–2% earlier by more than 5 steps). F2 is safer after the grasp, but it lowers the carry, which might matter for bin-wall clearance. To compare whole-episode outcomes rather than just the first close, I will extend the surrogate to full 500-step episodes with a simple contact model:
- the carton attaches rigidly when the fingers reach carton width with the grip site 0.8–5 cm below its top and within 2 cm horizontally;
- the fingers then stay at width until the integrated target opens past it;
- on release the carton drops upright to the floor;
- success is the task's final-step test.
I will validate it with the original weights. The predicted training success should be near the recorded 86% (it is optimistic, since tipping is not modelled), predicted target success should be clearly lower, and the per-seed agreement on the 20 target seeds should be informative.

```python
def full_surrogate(Wc, O, Aa, top_off, t0=5, T=500, dz_milk=0.0, tf=None, grip_shift=0.0, fc=0.0225, dmin=0.008, dmax=0.05, return_info=False):
    E=O.shape[0]; o=O[:,t0].copy(); half=top_off
    if dz_milk:
        o[:,9]+=dz_milk; R0=Rr.from_quat(o[:,52:56]).as_matrix(); o[:,0:3]+=np.einsum('nji,j->ni',R0,np.array([0,0,dz_milk]))
    q=o[:,14:21].copy(); qd=o[:,35:42].copy(); fq=o[:,60].copy(); fv=o[:,62].copy()
    y=np.array([finger_target_hist(Aa[i,:t0,7],FK_K)[t0] for i in range(E)])
    mp=o[:,7:10].copy(); mq=o[:,10:14].copy()
    att=np.zeros(E,bool); prel=np.zeros((E,3)); Rrel_=np.tile(np.eye(3),(E,1,1))
    eq_prev=o[:,52:56].copy(); es_prev=o[:,56:60].copy()
    info=dict(grasp_step=np.full(E,-1),grasp_depth=np.full(E,np.nan),n_miss=np.zeros(E,int),release_xy=np.full((E,2),np.nan),min_bottom_cross=np.full(E,np.nan))
    for t in range(t0,T):
        oi=tf(o) if tf is not None else o
        x,_,_,_,_,out=policy_forward(Wc,oi); out=out.copy(); out[:,7]+=grip_shift; a=np.clip(out,-1,1)
        q1=q+CQ[:,0]*qd+CQ[:,1]*0.05*a[:,:7]; qd1=CV[:,0]*qd+CV[:,1]*0.05*a[:,:7]; qa1=CA[:,0]*qd+CA[:,1]*0.05*a[:,:7]
        y=np.clip(y-FK_K*np.sign(a[:,7]),0,0.04)
        fq1=np.clip(fq+FCP[0]*fv+FCP[1]*(y-fq),0,0.04); fv1=FCV[0]*fv+FCV[1]*(y-fq)
        p,Rf=fk_pos(q1); Re_=Rf@R_REL
        # release
        rel_now=att&(y>fc+0.001)
        if rel_now.any():
            att[rel_now]=False; info['release_xy'][rel_now]=mp[rel_now,:2]
            mp[rel_now,2]=0.80+half  # drops upright
        # attached carton follows hand
        if att.any():
            mp[att]=p[att]+np.einsum('nij,nj->ni',Re_[att],prel[att]); 
            fq1[att]=fc; fv1[att]=0.0
            cr=att&(mp[:,1]>-0.02)&(mp[:,1]<0.05)
            info['min_bottom_cross'][cr]=np.fmin(info['min_bottom_cross'][cr],mp[cr,2]-half)
        # grasp / miss on finger crossing
        cross=(~att)&(fq1<=fc)&(fq>fc)
        if cross.any():
            depth=(mp[:,2]+half)-p[:,2]; hd=np.linalg.norm(p[:,:2]-mp[:,:2],axis=1)
            ok=cross&(depth>=dmin)&(depth<=dmax)&(hd<0.02)&(mp[:,1]<0)
            att[ok]=True; fq1[ok]=fc; fv1[ok]=0.0
            prel[ok]=np.einsum('nji,nj->ni',Re_[ok],mp[ok]-p[ok])
            first=ok&(info['grasp_step']<0); info['grasp_step'][first]=t+1; info['grasp_depth'][first]=depth[first]
            info['n_miss'][cross&~ok]+=1
        Rprev=Rr.from_quat(o[:,52:56]); relp=np.einsum('nji,nj->ni',Rprev.as_matrix(),o[:,7:10]-o[:,49:52])
        rq=(Rprev.inv()*Rr.from_quat(o[:,10:14])).as_quat(); rq=rq*np.where(rq[:,3:4]<0,-1,1)
        q,qd,fq,fv=q1,qd1,fq1,fv1
        eq=quat_cont(Rr.from_matrix(Re_).as_quat(),eq_prev); es=quat_cont(Rr.from_matrix(Re_@C_SITE).as_quat(),es_prev); eq_prev,es_prev=eq,es
        o=o.copy(); o[:,0:3]=relp; o[:,3:7]=rq; o[:,7:10]=mp; o[:,14:21]=q; o[:,21:28]=np.cos(q); o[:,28:35]=np.sin(q)
        o[:,35:42]=qd; o[:,42:49]=qa1; o[:,49:52]=p; o[:,52:56]=eq; o[:,56:60]=es; o[:,60]=fq; o[:,61]=-fq; o[:,62]=fv; o[:,63]=-fv
    inside=(mp[:,0]>-0.095)&(mp[:,0]<0.10)&(mp[:,1]>0.035)&(mp[:,1]<0.28)&(mp[:,2]>0.80)&(mp[:,2]<0.90)
    succ=inside&(np.linalg.norm(p-mp,axis=1)>0.042)
    info['succ']=succ; info['final_mp']=mp
    return info
import time; t_=time.time()
inf_tr=full_surrogate(Worig,Oo,Oa,0.081)
print('time',round(time.time()-t_,1),'s')
print('TRAIN geom: pred success',inf_tr['succ'].mean(),' recorded',tr['success'].mean(),' agreement',(inf_tr['succ']==tr['success']).mean(),
      ' grasp frac',(inf_tr['grasp_step']>0).mean(),' median grasp step',np.median(inf_tr['grasp_step'][inf_tr['grasp_step']>0]))
inf_tg20=full_surrogate(Worig,To,Ta,0.062)
print('TARGET 20 recorded seeds: pred',inf_tg20['succ'].astype(int),'\n                     rec ',tg['success'].astype(int),' agreement',(inf_tg20['succ']==tg['success']).mean())
inf_tgT=full_surrogate(Worig,Oo,Oa,0.062,dz_milk=-0.0185)
print('TARGET geom (100 init states): pred success',inf_tgT['succ'].mean(),' grasp frac',(inf_tgT['grasp_step']>0).mean(),' mean misses',inf_tgT['n_miss'].mean())
```