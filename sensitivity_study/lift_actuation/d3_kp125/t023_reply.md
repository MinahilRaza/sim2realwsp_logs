HYPOTHESIS: A 3-step action delay plus a 1.22 times stronger arm response destabilise the lateral/yaw feedback of the policy (joints 0, 2, 4, 6). The resulting limit cycle also lengthens the negative runs of the sign-integrating gripper command, so the cube is missed or released.

By the checks I fixed beforehand, B (lateral rows 0.175, vertical rows 0.425) passes. A (uniform 0.175) is stable everywhere, but its estimated 95th percentile time to lift is 415 steps, over the 350 limit. C (vertical 1/1.22) misses the 95% rule on several sets (train far 0.86, train held 0.94, target held 0.93), and delay 4 and gain 1.2 make it worse. B is stable on 95 to 100% of states at delays 2, 3 and 4, and on 91 to 100% at 1.2 times the gain, against 0 to 9% for the original on the target plant. It sits exactly on the limit in one set (train far 0.95), and the same 5% fail at d = 2, 3 and 4 and on the training plant, so those look like a delay-independent saddle and not a margin problem. Its estimated time to lift is 149 steps median, 245 at the 95th percentile, and the slowest lateral time constant of about 27 steps is five times shorter than that descent, so alignment should be complete. B is also not a re-tuned number: both scales are the 6 dB rule applied to the group critical gains. I have compared three row-scaling candidates and two other families (W0 predictor, vel/acc attenuation), plus a handful of uniform strengths.

I save B now and check the saved tensors against the original. Remaining doubts that this cannot settle: the time estimate is a projection on recorded training paths, the linear model ignores saturation and contact, and the held cube rotation with the hand is only partly supported. After saving I look at what the edit does on every recorded state by phase: saturation, arm action size and direction, and the a7 output, which must be identical to the original.

```python
W=rowscale(0.175,0.425)
for k in ('W2','b2'): save_edit(k,W[k])
cur=current_weights(); print('edited tensors:',edited()); 
for k in NAMES: 
    d=np.abs(np.array(cur[k])-P[k]); print(k,'changed entries',int((d>0).sum()),'of',d.size)
print('row ratios W2',np.round(np.array([np.linalg.norm(cur['W2'][i])/np.linalg.norm(P['W2'][i]) for i in range(8)]),4),'b2',np.round(np.array(cur['b2'])/P['b2'],4))
for nm,d in (('train',tr),('target',tg)):
    for pn,f in (('far',fa_),('near',fn_),('held',held)):
        X=np.concatenate([d['obs'][e][f(d['obs'][e])] for e in range(len(d['obs']))]); b=policy_act(P,X); q=policy_act(cur,X)
        e0=b[:,:7]@J.T; e1=1.22*q[:,:7]@J.T; c=(e0*e1).sum(1)/(np.linalg.norm(e0,axis=1)*np.linalg.norm(e1,axis=1)+1e-9)
        print(nm,pn,'n',len(X),'sat frac orig/new',np.round((np.abs(b[:,:7])>0.99).mean(),3),np.round((np.abs(q[:,:7])>0.99).mean(),3),'mean|a| orig/new',np.round(np.abs(b[:,:7]).mean(),2),np.round(np.abs(q[:,:7]).mean(),2),'eef dir cos median/10th',np.round(np.median(c),3),np.round(np.percentile(c,10),3),'a7 max diff',np.abs(b[:,7]-q[:,7]).max())
import shutil; shutil.copytree('/work/edited','/work/best_1',dirs_exist_ok=True)
open('/work/notes.md','a').write('''
## after run 22
- Oscillation is lateral: 0.5-2.5 Hz joint-vel power ratio target/train 26.7,.9,34.6,1.8,33.4,4.4,30.8 (joints 0..6). Critical gain lateral rows 0.35 (10th pct), vertical 0.85 -> 6 dB rule s_lat=0.175, s_sag=0.425 (fixed before seeing).
- Compared: A uniform .175 (time 95th pct 415 > 350, fails), B (.175 lat, .425 sag) passes checks, C (.175, .82) fails margin. SAVED B (W2, b2 rows only), copy in /work/best_1. Not a controller; no W0/W1 change.
''')
```