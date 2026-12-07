HYPOTHESIS: A constant 3-step action delay plus a stiffer arm controller (kp about 75) makes the near bang-bang policy limit-cycle with large amplitude; the delay and stiffness are well supported, but the limit-cycle mechanism, the gripper-flip route to drops and the absence of other changes are not yet tested.

An edit is saved (best_1), but going back over my evidence, several statements are stronger than what I tested. In turn 5 I said the hypothesis needed a spectral radius below 1 in training and above 1 in the target; the table gave 1.44 (training) against 1.27 (target), so that prediction failed, and "chatter bounded by the clip" is an explanation I made afterwards. I also wrote that gripper flips are driven by joint_vel, but I zeroed velocity and acceleration together, and I never checked whether a commanded opening precedes the drops. "No heavier cube" rests on a residual with a constant fitted from early free motion; friction was not examined. The count so far is 12 output-gain variants (2 uniform, 4 modal, 6 row) plus 2 predictor-only and 2 combined predictor variants; cap 0.30 is a judgement between 0.25 and 0.35, not something the data picked.

Tests now: (1) relay theory predicts oscillation period and speed amplitude from the plant alone, for delay-only, stiffness-only and both, so I compare them with the recorded spectra; a mismatch refutes the limit-cycle account and shows which factor matters. (2) Separate velocity, acceleration and finger-velocity counterfactuals on the gripper output. (3) At each drop, was the effective (lag-3) command open beforehand, against the base rate in matched held steps? (4) Slip rate, sag and finger speed while held, training against target. (5) Oscillation in failed against successful target episodes.

```python
# (1) describing-function prediction: discrete plant a -> q, phase crossover at -180 deg; relay amplitude 1
def G(wd,kp,d,lead=0.07):
    z=np.exp(1j*wd); g1,h1,g2,h2=plant(kp); V_=h2/(z-g2); Q_=(h1+g1*V_)/(z-1); return Q_*z**(-d), V_*z**(-d)
for lead in (0,0.07):
    for kp,d in ((50,0),(50,3),(75,0),(75,3)):
        ws=np.linspace(.05,np.pi-1e-3,6000); g=np.array([(lambda a:(a[0]+lead*a[1]))(G(w,kp,d)) for w in ws]); ph=np.unwrap(np.angle(g))
        ix=np.where(ph<=-np.pi)[0]
        if len(ix): w=ws[ix[0]]; qv=G(w,kp,d); print('lead',lead,'kp',kp,'d',d,'period %.1f steps'%(2*np.pi/w),'speed amp %.3f rad/s'%(4/np.pi*abs(qv[1])),'pos amp %.1f mrad'%(4/np.pi*abs(qv[0])*1e3),'critical k %.0f'%(1/abs(g[ix[0]])))
        else: print('lead',lead,'kp',kp,'d',d,'no crossover below Nyquist')
for n,d in (('train',tr),('target',te)):
    v=d['obs'][:,150:450,31:38].astype(float); v=v-v.mean(1,keepdims=True); sp=(np.abs(np.fft.rfft(v,axis=1))**2).mean(0); fr_=np.fft.rfftfreq(300)
    print(n,'peak period per joint (steps)',np.round(1/fr_[1:][sp[1:].argmax(0)],1),'velocity amp (rms*sqrt2)',np.round(np.sqrt(2)*v.std((0,1)),3))
# (2) separate counterfactuals on gripper output in lifted states
for n,d in (('train',tr),('target',te)):
    m=d['is_success'].copy(); m[:,:120]=False; o=d['obs'][m].astype(float); o=o[np.random.default_rng(0).choice(len(o),min(3000,len(o)),replace=False)]
    for nm,sls in (('recorded',[]),('vel',[slice(31,38)]),('acc',[slice(38,45)]),('gripvel',[slice(58,60)]),('vel+acc',[slice(31,45)]),('all3',[slice(31,45),slice(58,60)])):
        x=o.copy()
        for sl in sls: x[:,sl]=0
        y=pre_out(W,x)[:,7]; print(n,'a7 zeroing',nm,'mean %.2f sd %.2f frac<0 %.3f'%(y.mean(),y.std(),(y<0).mean()))
# (3) drops: lifted run >=10 steps then lost
def drops(d):
    out=[]
    for i in range(len(d['obs'])):
        su=d['is_success'][i]
        for t in range(20,499):
            if su[t-10:t].all() and not su[t:t+5].any(): out.append((i,t))
    return out
for n,d,L in (('train',tr,0),('target',te,3)):
    D=drops(d); a7=d['actions'][:,:,7]; w=d['obs'][:,:,56]-d['obs'][:,:,57]
    pre=[(a7[i,max(0,t-L-12):t-L]<0).mean() for i,t in D]; run=[max((len(list(g)) for k,g in __import__('itertools').groupby(a7[i,max(0,t-L-12):t-L]<0) if k),default=0) for i,t in D]
    base=[];brun=[]
    r=np.random.default_rng(1)
    while len(base)<300:
        i=r.integers(len(a7)); t=r.integers(40,480)
        if d['is_success'][i,t-12:t+10].all():
            s_=a7[i,t-L-12:t-L]<0; base.append(s_.mean()); brun.append(max((len(list(g)) for k,g in __import__('itertools').groupby(s_) if k),default=0))
    print(n,'drops',len(D),'frac open cmd in 12 effective steps before drop',np.round(np.mean(pre),3) if D else None,'longest open run',np.round(np.mean(run),2) if D else None,'| base rate held',np.round(np.mean(base),3),'run',np.round(np.mean(brun),2))
    print('   width change over the 6 steps before drop (mm):',np.round([1e3*(w[i,t]-w[i,t-6]) for i,t in D],1)[:20])
# (4) slip, sag, finger speed
for n,d,L in (('train',tr,0),('target',te,3)):
    sl_=[];vg=[]
    for i in range(len(d['obs'])):
        su=d['is_success'][i]
        for t in range(120,470,10):
            if su[t:t+20].all(): sl_.append((d['obs'][i,t+20,7:10]-d['obs'][i,t,7:10]).astype(float)/1.0*1e3); vg.append(np.abs(d['obs'][i,t:t+20,31:38]).mean())
    sl_=np.array(sl_); print(n,'slip over 1 s mm: median |x,y,z|',np.round(np.median(np.abs(sl_),0),2),'mean',np.round(sl_.mean(0),2),'n',len(sl_),'mean |v|',np.round(np.mean(vg),3),'corr(|slip|,|v|)',np.round(np.corrcoef(np.linalg.norm(sl_,axis=1),vg)[0,1],2))
    C=Atr if n=='train' else Ate; m=d['is_success'].copy(); m[:,:120]=False; rr=resid(d,C,L)[m]; a=d['actions'][m][:,:7]; un=np.abs(a)<.95
    print('   held residual/B per joint (unsaturated)',np.round([np.nanmean(rr[un[:,j],j])/C[j,1] for j in range(7)],3))
# (5) oscillation: failures vs successes
osc=te['obs'][:,100:,31:38].std((1,2)); print('osc rms failures %.3f +- %.3f  successes %.3f +- %.3f'%(osc[~te['success']].mean(),osc[~te['success']].std(),osc[te['success']].mean(),osc[te['success']].std()))
```