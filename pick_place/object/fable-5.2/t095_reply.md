HYPOTHESIS: The target carton is shorter but not narrower, so the policy's timed, height-blind finger closing narrows the fingers to the carton's width before the pads are below its lowered top edge; the fix must block that narrowing without stopping the finger motion that drives the dive.

The recordings say being deep with wide fingers is mostly benign: among episodes where the site reached 3 cm below the top with the fingers still more than 3 mm wider than the final grasp, 8 of 9 in training and 3 of 3 in the target succeeded. Training first touches at 1.75–3.0 cm succeed 92–95% of the time, against 72–83% when shallower and 4 of 6 when deeper than 3 cm. So I will aim the release at the lower part of that band rather than its top.

In the model the interlock with d0 = 0.013 gives no shallow closures at 31, 29 or 25 mm, and touch depths for the commoner wide gaps (29–31 mm) with a median of 2.5–2.9 cm. The deeper d0 = 0.016 pushes about half of the 29 mm cases past the palm limit, so 0.013 is the better depth. For the width threshold, 36 mm keeps the fingers above 35.5 mm while shallow (35 mm lets them dip to 32.8 mm, right at the widest recorded touch gap), but showed 6% "never" in the larger set.

I will now separate true aborts from approaches that simply ran out of horizon, using a longer rollout and an explicit rule (the hand rose 2 cm from its deepest point without the fingers ever narrowing), for width thresholds of 35, 35.5 and 36 mm. I will also run the tall training carton to see what the interlock does in the training environment.

```python
def eval_gate3(W, d, milk_z, name, back=30, T=140, verbose=True):
    eps=[e for e in range(d['obs'].shape[0]) if first_close_step(d,e) is not None and first_move(d,e)>20]
    t0s=np.array([max(first_close_step(d,e)-1, first_move(d,e)-back, 12) for e in eps])
    ro_=kin_rollout2(W,d,eps,t0s,T=T,milk_z=milk_z)
    ob=ro_['obs']; top=0.8+TOP_RATIO*(ob[:,:,9]-0.8); dep=(top-ob[:,:,51])*100; f=ob[:,:,60]*1000
    res=[]
    for i,e in enumerate(eps):
        hit=np.where(f[i]<=30)[0]; k30=int(hit[0]) if len(hit) else None
        if k30 is not None:
            cls='shallow' if dep[i,k30]<1.75 else ('good' if dep[i,k30]<=3.3 else 'palm-first'); d30=dep[i,k30]
            fmin_before=f[i,:k30][dep[i,:k30]<1.0].min() if (dep[i,:k30]<1.0).any() else np.nan
        else:
            kmax=int(np.argmax(dep[i])); d30=np.nan
            cls='abort' if dep[i,kmax:].min()<dep[i,kmax]-2.0 else 'still approaching'
            fmin_before=f[i][dep[i]<1.0].min()
        hit25=np.where(f[i]<=25)[0]; d25=dep[i,hit25[0]] if len(hit25) else np.nan
        res.append({'ep':e,'cls':cls,'d30':d30,'d25':d25,'k30':k30 if k30 is not None else np.nan,'max_depth':dep[i].max(),'fmin_shallow':fmin_before})
    df_=pd.DataFrame(res); n=len(df_)
    if verbose:
        vc=df_.cls.value_counts()
        print('%-30s n=%3d | '%(name,n)+' '.join('%s %.2f'%(k,vc.get(k,0)/n) for k in ('shallow','good','palm-first','abort','still approaching'))+
              ' | depth at 30 mm: p10 %.2f med %.2f p90 %.2f | at 25 mm: med %.2f | min half-gap while shallower than 1 cm: p5 %.1f med %.1f'%(df_.d30.quantile(.1),df_.d30.median(),df_.d30.quantile(.9),df_.d25.median(),df_.fmin_shallow.quantile(.05),df_.fmin_shallow.median()))
    return df_
variants4={'orig':Worig,'C3 depth-only':Wc3,'D d0=.013 fs=35':cand_D(0.013,0.035),'D d0=.013 fs=35.5':cand_D(0.013,0.0355),'D d0=.013 fs=36':cand_D(0.013,0.036),'D d0=.010 fs=36':cand_D(0.010,0.036)}
EV3={}
print('=== 20 recorded TARGET episodes ===')
for nm_v,Wv in variants4.items(): EV3[('tg',nm_v)]=eval_gate3(Wv,tg,None,nm_v)
print('=== 100 TRAIN initial states, carton shrunk to target height ===')
for nm_v,Wv in variants4.items(): EV3[('trs',nm_v)]=eval_gate3(Wv,tr,MZ_T,nm_v,back=18)
print('=== 100 TRAIN initial states, original tall carton (training environment; depth relative to the tall top) ===')
for nm_v,Wv in variants4.items(): EV3[('tr',nm_v)]=eval_gate3(Wv,tr,None,nm_v,back=18)
# which target episodes abort under each variant
for nm_v in variants4:
    df_=EV3[('tg',nm_v)]; ab=df_[df_.cls.isin(['abort','still approaching','shallow'])]
    print(nm_v,'-> target problem cases:',[(int(tg['seed'][int(r.ep)]),r.cls,round(r.max_depth,1)) for _,r in ab.iterrows()])
```