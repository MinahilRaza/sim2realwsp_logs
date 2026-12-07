HYPOTHESIS: delaying the first close while the fingers are open and the hand is more than about 8 mm above the grasp height deepens marginal grasps without touching the arm behaviour, and an input-reading shift on g2c z cannot do this because the descent is action-saturated.

All hidden units have small individual causal impact (least impactful h1 about 0.004 rms, h0 about 0.01), so reusing one of each for a gate costs little. First I want offline evidence for the comparison between two fundamentally different fixes. (a) Reading shift: shift perceived g2c z by -10/-20 mm and see how the clipped arm command in the closing window changes (I expect almost nothing because joint 1 is saturated). (b) Gate: estimate the new closing step and hand depth using counterfactual states (recorded arm state, fingers set to the open values) for the penalty form beta*sigmoid((-gz - z1)/w).

```python
sig=lambda u: 1/(1+np.exp(-u))
# (a) reading shift on g2c z in the closing window: effect on clipped actions and implied z command
for dz in [-0.010,-0.020]:
    o2=ob.copy(); o2[:,9]+=dz
    a_new=np.clip(raw_out(o2),-1,1); a_old=np.clip(base,-1,1)
    dzc=(zcmd(a_new)-zcmd(a_old))
    print('(a) shift g2c_z by %.0f mm: mean change in z-cmd %.3f mm/step (orig z-cmd mean %.2f); frac of states with changed arm action>0.05: %.2f'%(dz*1000, dzc.mean(), zcmd(a_old).mean(), (np.abs(a_new[:,:7]-a_old[:,:7]).max(1)>0.05).mean()))
# (b) gate: counterfactual closing time. Use recorded states t in [tc-12, tc+12], force fingers open obs
def cf_close(d, e, beta, z1, w, tmax=14):
    a=d['actions'][e]; o=d['obs'][e]
    tc=first_close(a[:,7]); 
    ts=np.arange(tc-14, tc+tmax); ob_=o[ts].copy()
    ob_[:,56]=0.0399; ob_[:,57]=-0.0400; ob_[:,58]=0.0; ob_[:,59]=0.0   # fingers open
    raw=policy_forward(Wd, ob_)[-1][:,7]
    gz=o[ts,9]
    pen=beta*sig((-gz-z1)/w)
    new=raw-pen
    # first positive (original rule and new rule), restricted to t>=tc-3
    m=ts>=tc-3
    t_old=ts[m][np.argmax(raw[m]>0)] if (raw[m]>0).any() else -1
    t_new=ts[m][np.argmax(new[m]>0)] if (new[m]>0).any() else -1
    return tc, t_old, t_new, (gz[ts==t_new][0]*1000 if t_new>=0 else np.nan), (gz[ts==t_old][0]*1000 if t_old>=0 else np.nan)
for (beta,z1,w) in [(0.4,0.008,0.003),(0.8,0.008,0.003),(0.8,0.004,0.003),(1.2,0.006,0.003)]:
    res_=np.array([cf_close(tr,e,beta,z1,w) for e in range(100)])
    ok_=(res_[:,2]>=0)
    delay=(res_[:,2]-res_[:,1])
    print('beta %.1f z1 %.0f mm w %.0f: closing found for %d/100 ; delay steps mean %.1f median %.0f max %.0f ; g2c_z at close old %.1f -> new %.1f mm ; frac with z<-15mm old %.2f new %.2f'%(
        beta,z1*1000,w*1000,ok_.sum(),delay[ok_].mean(),np.median(delay[ok_]),delay[ok_].max(),np.nanmean(res_[:,4]),np.nanmean(res_[:,3]),(res_[:,4]<-15).mean(),(res_[:,3]<-15).mean()))
```