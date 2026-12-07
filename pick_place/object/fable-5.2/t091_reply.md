HYPOTHESIS: The target carton is shorter (top about 5.7 cm above its origin instead of 7.5 cm), and the policy's timed, height-blind finger closing during the dive therefore meets the carton's top edge instead of its sides, so the carton is pinched, tipped or gripped too high and lost.

The seed 8 trace is not a model artefact: with the original weights the model follows the recording closely up to touch (2.88 cm against 3.06 cm). Under C3 the fingers stay fully open and the dive is slower, reaching 0 cm where the recording is already at 1.5 cm. Then at 1.26 cm the policy's own clamp-and-lift macro fires without any contact: the arm actions flip to lift and the ungated gripper output jumps to about +6. The gate still blocks at that depth, so the hand leaves empty. So C3 has a real failure mode: holding the fingers open slows the dive, and the lift can trigger before the release depth is reached.

To size this, I will run the model on many more initial states. All 100 training episodes can be reused as target-environment approaches by replacing the carton height with the target value (0.8624), starting just before the first close command, when the recorded state is still valid for the gated policy. I will compare C3 with earlier-release versions of the same gate on four numbers: the share of episodes where the gate releases, the share aborted (hand lifts away first), the release depth, and the predicted touch depth for wide and narrow touch gaps, capped at the 3.3 cm palm limit. If C3's abort share is a few percent it stays; if it is large, an earlier release (or a gate that leaves the dive undisturbed) is needed.

```python
def first_close_step(d,e,tmin=12):
    a7=d['actions'][e][:,7]; idx=np.where(a7[tmin:]>0)[0]
    return int(idx[0])+tmin if len(idx) else None
def eval_gate(W, d, milk_z, name, T=90, verbose=True, eps=None):
    eps=[e for e in (range(d['obs'].shape[0]) if eps is None else eps) if first_close_step(d,e) is not None]
    t0s=np.array([max(first_close_step(d,e)-1,12) for e in eps])
    ro_=kin_rollout2(W,d,eps,t0s,T=T,milk_z=milk_z)
    ob=ro_['obs']; top=0.8+TOP_RATIO*(ob[:,:,9]-0.8); dep=(top-ob[:,:,51])*100
    res=[]
    for i,e in enumerate(eps):
        pos=np.where(ro_['act'][i,:,7]>0)[0]
        # true release = first step of a run of >=3 close commands
        krel=-1
        for k in pos:
            if k+2<T and (ro_['act'][i,k:k+3,7]>0).all(): krel=int(k); break
        dmax_before=dep[i,:(krel if krel>=0 else T)].max() if (krel!=0) else dep[i,0]
        row={'ep':e,'t0':t0s[i],'released':krel>=0,'k_rel':krel,'rel_depth':dep[i,krel] if krel>=0 else np.nan,'max_depth_before':dmax_before,
             'rate_at_rel':(dep[i,krel]-dep[i,max(krel-3,0)])/max(min(krel,3),1)*10 if krel>=0 else np.nan}
        sf,sd,tl_,_=horiz_geom(ob[i]); row['fwd_at_rel']=sf[krel]*100 if krel>=0 else np.nan; row['side_at_rel']=sd[krel]*100 if krel>=0 else np.nan; row['tilt']=tl_[min(max(krel,0),T-1)]
        for ft in (33,27,21):
            if krel>=0:
                hit=np.where(ob[i,krel:,60]*1000<=ft)[0]
                row['touch%d_steps'%ft]=int(hit[0]) if len(hit) else np.nan
                row['touch%d_depth'%ft]=dep[i,krel+hit[0]] if len(hit) else np.nan
            else: row['touch%d_steps'%ft]=np.nan; row['touch%d_depth'%ft]=np.nan
        res.append(row)
    df_=pd.DataFrame(res)
    if verbose:
        r=df_[df_.released]
        s='%-22s n=%3d released %.2f | release depth cm p10 %.2f med %.2f p90 %.2f | descent at release mm/step med %.1f | steps to release med %d p90 %d'%(name,len(df_),df_.released.mean(),r.rel_depth.quantile(.1),r.rel_depth.median(),r.rel_depth.quantile(.9),r.rate_at_rel.median(),r.k_rel.median(),r.k_rel.quantile(.9))
        for ft in (33,27,21):
            dcol=r['touch%d_depth'%ft]
            s+='\n      touch at half-gap %d mm: steps med %.0f | depth p10 %.2f med %.2f p90 %.2f | frac <1.75: %.2f | frac >3.3 (palm first): %.2f | no touch %.2f'%(ft,r['touch%d_steps'%ft].median(),dcol.quantile(.1),dcol.median(),dcol.quantile(.9),(dcol<1.75).mean(),(dcol>3.3).mean(),dcol.isna().mean())
        print(s)
    return df_,ro_,dep
def gate_variant(d0,c=10.0): return cand_C(d0=d0,kappa=250.0,a=1.5,c=c)
MZ_T=float(np.median(tg['obs'][:,5,9]))
variants={'orig':Worig,'C3 d0=.011':Wc3,'d0=.008':gate_variant(0.008),'d0=.005':gate_variant(0.005),'d0=.002':gate_variant(0.002)}
print('check C3 rebuild equals saved:',max(np.abs(gate_variant(0.011)[n]-Wc3[n]).max() for n in NAMES))
EV={}
print('=== 20 recorded TARGET episodes (model from first close command) ===')
for nm_v,Wv in variants.items(): EV[('tg',nm_v)]=eval_gate(Wv,tg,None,nm_v)
print('=== 100 TRAIN initial states with the carton shrunk to the target size ===')
for nm_v,Wv in variants.items(): EV[('trs',nm_v)]=eval_gate(Wv,tr,MZ_T,nm_v)
```