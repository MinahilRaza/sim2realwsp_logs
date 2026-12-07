HYPOTHESIS: The target carton is shorter but not narrower, so the policy's timed, height-blind finger closing narrows the fingers to the carton's width before the pads are below its lowered top edge; the fix must block that narrowing without stopping the finger motion that drives the dive.

The delayed closure does not spoil the horizontal alignment. When the modelled fingers narrow to 30 mm under the interlock, the carton's offset from the grip site has a median of 0.43 cm forwards and 0.63 cm sideways (90th percentiles 1.2 and 1.6 cm), essentially the same as at the recorded first touch in successful training episodes (0.36 and 0.48 cm; 1.1 and 1.5 cm). The closure comes a median of 4 steps later than the recorded first touch. The recorded failures touched while still misaligned (target failures: median 1.0 cm forwards, 1.6 cm sideways), so closing later lets the hand finish aligning.

All of these predictions rest on a fitted model whose hand-height error is about 0.5 cm, so I want to know how sensitive the conclusions are to its two key rates. I will re-run the 100 short-carton approaches with the arm's response to actions scaled by 0.8 and 1.2 and the finger command rate scaled by 0.8 and 1.2. The fix is robust if the shallow share stays near zero and aborts stay low in all four cases; if a slower arm or faster fingers produces shallow closures, the release depth has too little margin.

```python
def kin_rollout_p(W,d,eps,t0s,T=110,milk_z=None,arm_gain=1.0,finger_rate=1.0):
    eps=list(eps); t0s=np.asarray(t0s); N=len(eps)
    O0=np.stack([d['obs'][e][t].astype(np.float64) for e,t in zip(eps,t0s)]); Om=np.stack([d['obs'][e][t-1].astype(np.float64) for e,t in zip(eps,t0s)])
    q=O0[:,14:21].copy(); qd=O0[:,35:42].copy(); qa=O0[:,42:49].copy(); f=0.5*(O0[:,60]-O0[:,61]); fv=0.5*(O0[:,62]-O0[:,63])
    milk_p=np.stack([d['obs'][e][5,7:10].astype(np.float64) for e in eps]); milk_q=np.stack([d['obs'][e][5,10:14].astype(np.float64) for e in eps])
    if milk_z is not None: milk_p[:,2]=milk_z
    c=np.array([recon_c(d['actions'][e][:t,7].astype(np.float64))[-1] for e,t in zip(eps,t0s)])
    prev_Re=quat_to_R(Om[:,52:56]); prev_pe=Om[:,49:52].copy(); prev_qe=Om[:,52:56].copy()
    OB=np.zeros((N,T,64))
    for t in range(T):
        ob,Re,pe,qe=synth_obs(q,qd,qa,f,fv,milk_p,milk_q,prev_Re,prev_pe,prev_qe)
        a=np.clip(np.asarray(policy_forward(W,ob)[5],dtype=np.float64),-1,1); OB[:,t]=ob
        q=q+arm_gain*CDQ[:,0]*a[:,:7]+CDQ[:,1]*qd; qd_new=arm_gain*CQD[:,0]*a[:,:7]+CQD[:,1]*qd; qa=arm_gain*CQA[:,0]*a[:,:7]+CQA[:,1]*qd; qd=qd_new
        c=np.clip(c+0.2*finger_rate*np.sign(a[:,7]),-1,1); Xf_=np.stack([f,fv,c,np.ones(N)],1); f_new=np.clip(Xf_@cf_q,0.0,0.04); fv=Xf_@cf_v; f=f_new
        prev_Re,prev_pe,prev_qe=Re,pe,qe
    return OB
def summarize_p(W,name,**kw):
    eps=[e for e in range(100) if first_close_step(tr,e) is not None and first_move(tr,e)>20]
    t0s=np.array([max(first_close_step(tr,e)-1,first_move(tr,e)-18,12) for e in eps])
    ob=kin_rollout_p(W,tr,eps,t0s,milk_z=MZ_T,**kw); top=Z_FLOOR+TOP_RATIO*(ob[:,:,9]-Z_FLOOR); dep=(top-ob[:,:,51])*100; f=ob[:,:,60]*1000
    cls=[]; d30=[]; d28=[]; mins=[]
    for i in range(len(eps)):
        hit=np.where(f[i]<=30)[0]
        if len(hit): dd=dep[i,hit[0]]; d30.append(dd); cls.append('shallow' if dd<1.75 else ('good' if dd<=3.3 else 'palm-first'))
        else: kmax=int(np.argmax(dep[i])); cls.append('abort' if dep[i,kmax:].min()<dep[i,kmax]-2.0 else 'approaching')
        h28=np.where(f[i]<=28)[0]; d28.append(dep[i,h28[0]] if len(h28) else np.nan)
        k1=np.where(dep[i]>=1.0)[0]; kk=int(k1[0]) if len(k1) else f.shape[1]; k0=np.where(dep[i]>=-1.5)[0]; k0=int(k0[0]) if len(k0) else 0
        if kk>k0: mins.append(f[i,k0:kk].min())
    vc=pd.Series(cls).value_counts(); n=len(cls); d28=np.array(d28)
    print('%-34s | '%name+' '.join('%s %.2f'%(k,vc.get(k,0)/n) for k in ('shallow','good','palm-first','abort','approaching'))+' | depth at 30 mm p10 %.2f med %.2f | at 28 mm p5 %.2f, frac<1.75 %.2f | min half-gap crossing top: min %.1f med %.1f'%(np.percentile(d30,10),np.median(d30),np.nanpercentile(d28,5),np.nanmean(d28<1.75),np.min(mins),np.median(mins)))
print('saved interlock, 100 short-carton approaches, model rates perturbed:')
summarize_p(WD2,'nominal model')
summarize_p(WD2,'arm response x0.8',arm_gain=0.8)
summarize_p(WD2,'arm response x1.2',arm_gain=1.2)
summarize_p(WD2,'finger command rate x0.8',finger_rate=0.8)
summarize_p(WD2,'finger command rate x1.2',finger_rate=1.2)
print('original weights for reference:')
summarize_p(Worig,'nominal model')
```