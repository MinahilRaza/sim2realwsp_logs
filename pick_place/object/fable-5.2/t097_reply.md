HYPOTHESIS: The target carton is shorter but not narrower, so the policy's timed, height-blind finger closing narrows the fingers to the carton's width before the pads are below its lowered top edge; the fix must block that narrowing without stopping the finger motion that drives the dive.

The toolkit is rebuilt and reproduces the earlier numbers: FK error 0.43 mm, the same joint and finger coefficients, and a rebuilt C3 that matches the saved one to within 2e-4 in the biases (the mean activations are now taken over a slightly different observation set). The timer reads 0.0 s, so wall-clock time is evidently frozen in this sandbox and I cannot measure cost; I will simply keep each run to about half the workload that timed out.

Now I repeat the comparison that was lost, on the 100 training initial states with the carton shrunk to the target height. Each approach is classified as shallow, good, palm first, abort (the hand rose 2 cm from its deepest point without the fingers ever narrowing to 30 mm) or still approaching at the end. The variants are the original, C3, and the interlock at d0 = 0.013 with width thresholds 35, 35.5 and 36 mm. The interlock is the better fix if it shows about zero shallow closures and clearly fewer aborts than C3.

```python
def eval_gate3(W,d,milk_z,name,back=30,T=110,eps=None,verbose=True):
    eps=[e for e in (range(d['obs'].shape[0]) if eps is None else eps) if first_close_step(d,e) is not None and first_move(d,e)>20]
    t0s=np.array([max(first_close_step(d,e)-1,first_move(d,e)-back,12) for e in eps])
    ro_=kin_rollout2(W,d,eps,t0s,T=T,milk_z=milk_z)
    ob=ro_['obs']; top=Z_FLOOR+TOP_RATIO*(ob[:,:,9]-Z_FLOOR); dep=(top-ob[:,:,51])*100; f=ob[:,:,60]*1000
    res=[]
    for i,e in enumerate(eps):
        hit=np.where(f[i]<=30)[0]; k30=int(hit[0]) if len(hit) else None
        if k30 is not None:
            d30=dep[i,k30]; cls='shallow' if d30<1.75 else ('good' if d30<=3.3 else 'palm-first')
            sh=dep[i,:k30]<1.0; fmin_sh=f[i,:k30][sh].min() if sh.any() else np.nan
        else:
            kmax=int(np.argmax(dep[i])); d30=np.nan; cls='abort' if dep[i,kmax:].min()<dep[i,kmax]-2.0 else 'still approaching'
            sh=dep[i]<1.0; fmin_sh=f[i][sh].min() if sh.any() else np.nan
        hit25=np.where(f[i]<=25)[0]; hit33=np.where(f[i]<=33)[0]
        k1=np.where(dep[i]>=-1)[0]; k2=np.where(dep[i]>=1)[0]
        res.append({'ep':e,'cls':cls,'d30':d30,'d25':dep[i,hit25[0]] if len(hit25) else np.nan,'d33':dep[i,hit33[0]] if len(hit33) else np.nan,'k30':k30 if k30 is not None else np.nan,
                    'max_depth':dep[i].max(),'fmin_shallow':fmin_sh,'dive_rate':20.0/(k2[0]-k1[0]) if len(k1) and len(k2) and k2[0]>k1[0] else np.nan})
    df_=pd.DataFrame(res); n=len(df_)
    if verbose:
        vc=df_.cls.value_counts()
        print('%-22s n=%3d | '%(name,n)+' '.join('%s %.2f'%(k,vc.get(k,0)/n) for k in ('shallow','good','palm-first','abort','still approaching'))+
              '\n        depth at 30 mm: p10 %.2f med %.2f p90 %.2f | at 25 mm: med %.2f | min half-gap while shallower than 1 cm: p5 %.1f med %.1f | dive rate med %.1f mm/step'%(
              df_.d30.quantile(.1),df_.d30.median(),df_.d30.quantile(.9),df_.d25.median(),df_.fmin_shallow.quantile(.05),df_.fmin_shallow.median(),df_.dive_rate.median()))
    return df_,ro_,dep
EV3={}
print('=== 100 TRAIN initial states, carton shrunk to target height (free-space closed-loop model) ===')
for nm_v,Wv in (('orig',Worig),('C3 depth-only',Wc3),('D d0=.013 fs=35',cand_D(0.013,0.035)),('D d0=.013 fs=35.5',cand_D(0.013,0.0355)),('D d0=.013 fs=36',cand_D(0.013,0.036))):
    EV3[('trs',nm_v)]=eval_gate3(Wv,tr,MZ_T,nm_v,back=18)[0]
```