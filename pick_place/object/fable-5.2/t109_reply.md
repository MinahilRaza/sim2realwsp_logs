HYPOTHESIS: The target carton is shorter but not narrower, so the policy's timed, height-blind finger closing narrows the fingers to the carton's width before the pads are below its lowered top edge; the fix must block that narrowing without stopping the finger motion that drives the dive.

Splitting the modelled approaches by hand tilt shows no weak spot for far cartons: in every tilt band the shallow share is 0%, the finger floor while crossing the top stays at 32.3 mm or more, and the only two aborts are near cartons. Far cartons do get more palm-first closures (36–50% against 18%) and poorer sideways alignment, and those seeds already succeed only 36% of the time in training, so they will remain the hardest cases. The recorded target failures cluster there (8 of 10 at tilt 33° or more) because the far approaches begin their continuous closing 1–3 cm above the top, which the interlock holds back. I see no need for a tilt allowance.

One gap in the model evidence remains: all rollouts began at most 18–30 steps before the recorded first touch. The interlock also limits finger dithering earlier in the approach, and the arm reads the finger state, so the early approach could in principle drift. I will run the saved weights from the very first close command of each episode, with a longer horizon, on the 20 target approaches and the 100 short-carton approaches, and check that the classification is unchanged (no shallow closures, few aborts) and that arrival is not badly delayed.

```python
def full_approach(W,d,milk_z,name,T=135):
    eps=[e for e in range(d['obs'].shape[0]) if first_close_step(d,e) is not None and first_move(d,e)>20]
    t0s=np.array([max(first_close_step(d,e)-1,12) for e in eps])
    ro_=kin_rollout2(W,d,eps,t0s,T=T,milk_z=milk_z); ob=ro_['obs']; top=Z_FLOOR+TOP_RATIO*(ob[:,:,9]-Z_FLOOR); dep=(top-ob[:,:,51])*100; f=ob[:,:,60]*1000
    cls=[]; d30=[]; arr=[]; mins=[]; hz=[]
    for i,e in enumerate(eps):
        k1=np.where(dep[i]>=1.0)[0]; kk=int(k1[0]) if len(k1) else T; k0=np.where(dep[i]>=-1.5)[0]; k0=int(k0[0]) if len(k0) else 0
        # only count closures that happen once the hand is near the carton (site within 2 cm above the top or lower)
        near=np.where((f[i]<=30)&(dep[i]>=-2.0))[0]
        if len(near):
            k=int(near[0]); dd=dep[i,k]; d30.append(dd); cls.append('shallow' if dd<1.75 else ('good' if dd<=3.3 else 'palm-first')); arr.append(t0s[i]+k-first_move(d,e))
            sf,sd,_,_=horiz_geom(ob[i,k:k+1]); hz.append((abs(sf[0])*100,abs(sd[0])*100))
        else:
            kmax=int(np.argmax(dep[i])); cls.append('abort' if dep[i,kmax:].min()<dep[i,kmax]-2.0 else 'approaching')
        if kk>k0: mins.append(f[i,k0:kk].min())
    vc=pd.Series(cls).value_counts(); n=len(cls); hz=np.array(hz)
    print('%-34s n=%3d horizon med %d steps | '%(name,n,int(np.median(T-0*t0s)))+' '.join('%s %.2f'%(k,vc.get(k,0)/n) for k in ('shallow','good','palm-first','abort','approaching'))+
          '\n      depth at 30 mm p10 %.2f med %.2f p90 %.2f | finger floor while crossing top: min %.1f med %.1f | closure step minus recorded first-touch step: med %.0f p10 %.0f p90 %.0f | |fwd| med %.2f p90 %.2f, |side| med %.2f p90 %.2f | start step med %d'%(
          np.percentile(d30,10),np.median(d30),np.percentile(d30,90),np.min(mins),np.median(mins),np.median(arr),np.percentile(arr,10),np.percentile(arr,90),np.median(hz[:,0]),np.percentile(hz[:,0],90),np.median(hz[:,1]),np.percentile(hz[:,1],90),int(np.median(t0s))))
    return cls
print('whole approach from the first close command (free-space model):')
c1=full_approach(WD2,tg,None,'saved interlock, 20 target approaches')
c2=full_approach(Worig,tg,None,'original, 20 target approaches')
c3=full_approach(WD2,tr,MZ_T,'saved interlock, 100 short-carton')
c4=full_approach(Worig,tr,MZ_T,'original, 100 short-carton')
```