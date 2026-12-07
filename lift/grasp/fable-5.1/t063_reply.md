HYPOTHESIS: The target's rigid contacts (fingers stop at the cube surface instead of sinking in as in training) break the sloppy learned grasps: diagonal/off-centre grasps pop out or wedge, leaving the network in unseen input states (asymmetric fingers, cube on its side) where it stops acting, and even clean holds carry the cube ~1 cm lower with slow slip, eroding the success margin.

Edit C is saved and verified exactly (the edited network on raw observations equals the A+B network on observations with eef_z lowered by 2 cm, max difference 1e-7). I now run a consolidated validation of the full edit (A+B+C) against the original policy over all recorded data: per-phase action-change statistics on the 100 training and 20 target episodes, the behaviour in the training failure episodes (which include the side-lying-cube deadlocks and wedges that motivated A and B), and a per-episode target summary (steps changed, predicted eef dz in changed steps, gripper sign). This should show that changes concentrate in the stuck/deadlock states and in the closing window/hold chatter, with the 17 clean target episodes essentially untouched; large changes in normal approach or lift phases would be a warning sign.

```python
Worig={n:load_original(n) for n in NAMES}
def phase_labels(obs,acts,e):
    o=obs[e]; s=grasp_stats(obs,acts,e); tc=s['t_close']; fl=s['first_lift']; d=np.linalg.norm(o[:,7:10],axis=1); lifted=o[:,2]>0.84
    ph=np.empty(500,dtype=object)
    for t in range(500):
        if t<tc-5: ph[t]='approach'
        elif t<tc+5: ph[t]='closing'
        elif fl>=0 and t<fl+15: ph[t]='lift'
        elif lifted[t]: ph[t]='hold'
        else: ph[t]='stuck/recovery'
    return ph
for lbl,obs,acts,E in [("TRAIN",otr,atr,100),("TARGET",otg,atg,20)]:
    agg={}
    for e in range(E):
        o=obs[e]; a0=policy_act(Worig,o); a1=policy_act(W,o); d=np.abs(a1-a0); ph=phase_labels(obs,acts,e)
        for p in ['approach','closing','lift','hold','stuck/recovery']:
            m_=ph==p
            if m_.sum()==0: continue
            A=agg.setdefault(p,[0,0,0,0,0.0]); A[0]+=m_.sum(); A[1]+=(d[m_].max(1)>0.1).sum(); A[2]+=(d[m_].max(1)>0.3).sum(); A[3]+=(np.sign(a0[m_,7])!=np.sign(a1[m_,7])).sum(); A[4]+=d[m_,:7].sum()
    print(lbl," | ".join("%s: n=%d >0.1 %.1f%% >0.3 %.1f%% a7flip %.1f%% mean|da_arm| %.3f"%(p,A[0],100*A[1]/A[0],100*A[2]/A[0],100*A[3]/A[0],A[4]/A[0]/7) for p,A in agg.items()))
print("\nTRAIN failure episodes (orig policy): steps changed >0.3 and predicted dz / a7 in those steps")
for e in np.where(~tr['success'])[0]:
    o=otr[e]; a0=policy_act(Worig,o); a1=policy_act(W,o); d=np.abs(a1-a0).max(1); ch=np.where(d>0.3)[0]
    q=o[:,3:7]; tilt=np.degrees(2*np.arcsin(np.clip(np.linalg.norm(q[:,0:2],axis=1),0,1))); asym=np.abs(o[:,56]+o[:,57])
    print("ep%2d final cz %.3f fingers %s tilt_end %5.1f asym_end %.3f | changed %3d steps%s"%(e,o[-1,2],np.round(o[-1,56:58],3),tilt[-1],asym[-1],len(ch)," (t%d-%d) dz %.2f->%.2f a7 %.2f->%.2f"%(ch[0],ch[-1],deef(a0[ch])[:,2].mean(),deef(a1[ch])[:,2].mean(),a0[ch,7].mean(),a1[ch,7].mean()) if len(ch) else ""))
print("\nTARGET per episode: changed>0.3 steps, dz orig->new, a7 orig->new")
for e in range(20):
    o=otg[e]; a0=policy_act(Worig,o); a1=policy_act(W,o); d=np.abs(a1-a0).max(1); ch=np.where(d>0.3)[0]
    print("ep%2d succ %d: %3d steps%s"%(e,otg[e,-1,2]>0.84,len(ch)," (t%d-%d) dz %.2f->%.2f a7 %.2f->%.2f"%(ch[0],ch[-1],deef(a0[ch])[:,2].mean(),deef(a1[ch])[:,2].mean(),a0[ch,7].mean(),a1[ch,7].mean()) if len(ch) else ""))
```