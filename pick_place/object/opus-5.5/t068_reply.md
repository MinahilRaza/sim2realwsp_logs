HYPOTHESIS: The carton is about 3.6 cm shorter. The policy's approach is tuned to the training carton's top (descent and close timing from proprioception and dynamics), so in about half of target initial states the fingers first close above the shorter carton's top.

With the contact fix, the surrogate now grasps in 95% of training-geometry episodes (median depth 3.9 cm, recorded 2.9 cm). But it loses the carton afterwards and drops it far outside the bins, giving only 33% predicted success. A likely cause is that the held finger position I feed the policy (25 mm) differs from what it saw while holding in training (median 22.4 mm). The policy may then read "grasp lost" and abort the carry. I will clamp the fingers to the observed holding width (22.4 mm) after contact detection at 25 mm, release only when the integrated finger target opens past 25 mm, and retest. If predicted training success rises to roughly 75–90% with sensible release positions over the compartment, the full surrogate is usable for ranking fixes. Otherwise I stop investing in it.

```python
def full_surrogate2(Wc, O, Aa, half, t0=5, T=500, dz_milk=0.0, tf=None, grip_shift=0.0, fcontact=0.025, fhold=0.0224, dmin=0.008, hdmax=0.025):
    E=O.shape[0]; o=O[:,t0].copy()
    if dz_milk:
        o[:,9]+=dz_milk; R0=Rr.from_quat(o[:,52:56]).as_matrix(); o[:,0:3]+=np.einsum('nji,j->ni',R0,np.array([0,0,dz_milk]))
    q=o[:,14:21].copy(); qd=o[:,35:42].copy(); fq=o[:,60].copy(); fv=o[:,62].copy()
    y=np.array([finger_target_hist(Aa[i,:t0,7],FK_K)[t0] for i in range(E)]); mp=o[:,7:10].copy()
    att=np.zeros(E,bool); prel=np.zeros((E,3)); eq_prev=o[:,52:56].copy(); es_prev=o[:,56:60].copy()
    info=dict(grasp_step=np.full(E,-1),grasp_depth=np.full(E,np.nan),n_miss=np.zeros(E,int),release_pos=np.full((E,3),np.nan),release_step=np.full(E,-1),min_bottom_cross=np.full(E,np.nan),max_lift=np.full(E,np.nan))
    for t in range(t0,T):
        oi=tf(o) if tf is not None else o
        x,_,_,_,_,out=policy_forward(Wc,oi); out=out.copy(); out[:,7]+=grip_shift; a=np.clip(out,-1,1)
        q1=q+CQ[:,0]*qd+CQ[:,1]*0.05*a[:,:7]; qd1=CV[:,0]*qd+CV[:,1]*0.05*a[:,:7]; qa1=CA[:,0]*qd+CA[:,1]*0.05*a[:,:7]
        y=np.clip(y-FK_K*np.sign(a[:,7]),0,0.04)
        fq1=np.clip(fq+FCP[0]*fv+FCP[1]*(y-fq),0,0.04); fv1=FCV[0]*fv+FCV[1]*(y-fq)
        p,Rf=fk_pos(q1); Re_=Rf@R_REL
        rel_now=att&(y>fcontact)
        if rel_now.any():
            att[rel_now]=False; info['release_pos'][rel_now]=mp[rel_now]; info['release_step'][rel_now]=t+1
            inbin=rel_now&(np.abs(mp[:,0]-0.10)<0.195)&(((mp[:,1]>-0.495)&(mp[:,1]<-0.005))|((mp[:,1]>0.035)&(mp[:,1]<0.525)))
            mp[inbin,2]=0.80+half; mp[rel_now&~inbin,2]=0.0  # outside bins -> on table/floor, fails
        if att.any():
            mp[att]=p[att]+np.einsum('nij,nj->ni',Re_[att],prel[att]); fq1[att]=fhold; fv1[att]=0.0
            info['max_lift'][att]=np.fmax(info['max_lift'][att],mp[att,2])
            cr=att&(mp[:,1]>-0.03)&(mp[:,1]<0.05); info['min_bottom_cross'][cr]=np.fmin(info['min_bottom_cross'][cr],mp[cr,2]-half)
        cross=(~att)&(fq1<=fcontact)&(fq>fcontact)
        if cross.any():
            depth=(mp[:,2]+half)-p[:,2]; hd=np.linalg.norm(p[:,:2]-mp[:,:2],axis=1)
            ok=cross&(depth>=dmin)&(hd<hdmax)&(mp[:,1]<0)&(mp[:,2]>0.81)
            att[ok]=True; fq1[ok]=fhold; fv1[ok]=0.0; prel[ok]=np.einsum('nji,nj->ni',Re_[ok],mp[ok]-p[ok])
            first=ok&(info['grasp_step']<0); info['grasp_step'][first]=t+1; info['grasp_depth'][first]=depth[first]; info['n_miss'][cross&~ok]+=1
        Rprev=Rr.from_quat(o[:,52:56]); relp=np.einsum('nji,nj->ni',Rprev.as_matrix(),o[:,7:10]-o[:,49:52])
        rq=(Rprev.inv()*Rr.from_quat(o[:,10:14])).as_quat(); rq=rq*np.where(rq[:,3:4]<0,-1,1)
        q,qd,fq,fv=q1,qd1,fq1,fv1
        eq=quat_cont(Rr.from_matrix(Re_).as_quat(),eq_prev); es=quat_cont(Rr.from_matrix(Re_@C_SITE).as_quat(),es_prev); eq_prev,es_prev=eq,es
        o=o.copy(); o[:,0:3]=relp; o[:,3:7]=rq; o[:,7:10]=mp; o[:,14:21]=q; o[:,21:28]=np.cos(q); o[:,28:35]=np.sin(q)
        o[:,35:42]=qd; o[:,42:49]=qa1; o[:,49:52]=p; o[:,52:56]=eq; o[:,56:60]=es; o[:,60]=fq; o[:,61]=-fq; o[:,62]=fv; o[:,63]=-fv
    inside=(mp[:,0]>-0.095)&(mp[:,0]<0.10)&(mp[:,1]>0.035)&(mp[:,1]<0.28)&(mp[:,2]>0.80)&(mp[:,2]<0.90)
    info['succ']=inside&(np.linalg.norm(p-mp,axis=1)>0.042); info['final_mp']=mp; return info
def RF(Wc,geom,O=None,Aa=None,**kw):
    if geom=='train': return full_surrogate2(Wc,Oo,Oa,0.081,**kw)
    if O is None: return full_surrogate2(Wc,Oo,Oa,0.062,dz_milk=-0.0185,**kw)
    return full_surrogate2(Wc,O,Aa,0.062,**kw)
def rep(inf,lab):
    g=inf['grasp_step']>0
    print(f"{lab:34s} succ {inf['succ'].mean():.2f} | grasp {g.mean():.2f} 1st-try {(g&(inf['n_miss']==0)).mean():.2f} depth med {np.nanmedian(inf['grasp_depth']):.3f} | released {np.mean(inf['release_step']>0):.2f} rel-step med {np.median(inf['release_step'][inf['release_step']>0]) if (inf['release_step']>0).any() else -1:.0f} | min bottom@cross med {np.nanmedian(inf['min_bottom_cross']):.3f}")
i1=RF(Worig,'train'); rep(i1,'ORIG train geom'); print('   agree with recorded',(i1['succ']==tr['success']).mean(), ' release pos sample',i1['release_pos'][:6].round(3).tolist())
i2=RF(Worig,'target',To,Ta); print('   target20 pred',i2['succ'].astype(int),' rec',tg['success'].astype(int),' agree',(i2['succ']==tg['success']).mean())
i3=RF(Worig,'target'); rep(i3,'ORIG target geom')
```