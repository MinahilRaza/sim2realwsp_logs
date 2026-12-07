HYPOTHESIS: A constant 3-step action delay is the main cause: it turns the near bang-bang policy's one-step chatter into a 13-18-step limit cycle that shakes the arm and, through the velocity inputs, makes the delayed gripper command open; the stiffer controller (kp about 75) adds roughly 20% amplitude, and a friction change is not yet excluded.

The relay test was a fair risk and the account survived it: the observed target period is 15.8 steps in five of seven joints, the predicted one 12.9-18.8 with a delay and about 5 or none without, while training shows period 2. It does not separate kp: delay alone predicts 0.18-0.19 rad/s, delay plus stiffness 0.22-0.23, observed 0.11-0.18. So stiffness comes from the one-step regression and is secondary. Two statements of mine need correcting in the notes. "Flips are driven by joint_vel" is true in the target (opening 0.269 to 0.130 with velocity zeroed, 0.290 with acceleration zeroed) but in training it is acceleration (0.188 to 0.020). Target drops do follow opening commands (0.46 against a base rate of 0.26, n=29, and fingers widen in most), whereas training drops do not (0.09 against 0.19), so these are different mechanisms. Oscillation size does not separate failures from successes (0.105 against 0.110): every target episode shakes, and that comparison gives no support for shaking as the cause of failure in a particular episode.

One result goes against "nothing else changed": slip while held is about 8 times larger in the target (0.25 against 0.03 mm/s) and within the target it does not correlate with arm speed (0.04). I now compare slip only in windows where the effective command was closed throughout, matched on arm acceleration, and check finger closing speed and whether the 9% static opening commands come from a few badly grasped episodes. If slip stays high in closed, calm windows, friction or grip force differs and the gain edit alone may not be enough.

```python
def windows(d,L,n=20):
    R=[]
    a7=d['actions'][:,:,7]
    for i in range(len(d['obs'])):
        su=d['is_success'][i]
        for t in range(110,478,5):
            if not su[t:t+n].all(): continue
            o=d['obs'][i]; g=o[:,7:10].astype(float)
            R.append((i,np.linalg.norm(g[t+n]-g[t])*1e3,(a7[i,t-L:t+n-L]<0).mean(),np.sqrt((o[t:t+n,38:45]**2).mean()),np.abs(o[t:t+n,31:38]).mean(),np.linalg.norm(g[t]),(o[t,56]-o[t,57])*1e3))
    return pd.DataFrame(R,columns='ep slip openfrac acc vel g0 width'.split())
WT=windows(tr,0); WG=windows(te,3)
for n,w in (('train',WT),('target',WG)):
    print(n,'windows',len(w),'episodes',w.ep.nunique())
    for lo,hi in ((-.01,.001),(.001,.2),(.2,.5),(.5,1.01)):
        s_=w[(w.openfrac>lo)&(w.openfrac<=hi)]; print('   open frac (%.2f,%.2f] n=%d eps=%d slip mm med %.2f p90 %.2f | acc %.2f vel %.3f |g0| %.4f'%(lo,hi,len(s_),s_.ep.nunique(),s_.slip.median() if len(s_) else np.nan,s_.slip.quantile(.9) if len(s_) else np.nan,s_.acc.mean(),s_.vel.mean(),s_.g0.mean()))
# matched: closed windows, calmest halves
for n,w in (('train',WT),('target',WG)):
    c=w[w.openfrac==0]
    if len(c)>5: print(n,'closed windows: corr slip-acc %.2f slip-vel %.2f slip-width %.2f slip-|g0| %.2f'%tuple(np.corrcoef(c.slip,c[k])[0,1] for k in ('acc','vel','width','g0')),'calmest third slip med',round(c[c.vel<=c.vel.quantile(.33)].slip.median(),2),'vel there',round(c[c.vel<=c.vel.quantile(.33)].vel.mean(),3))
# per-episode slip medians so that one episode cannot dominate
print('per-episode median slip, target closed windows:',np.round(WG[WG.openfrac==0].groupby('ep').slip.median().values,2),' train quantiles',np.round(WT[WT.openfrac==0].groupby('ep').slip.median().quantile([.1,.5,.9]).values,2))
# finger closing: steps from first sustained closing (5 steps of effective close) with open fingers
for n,d,L in (('train',tr,0),('target',te,3)):
    wd=d['obs'][:,:,56]-d['obs'][:,:,57]; a7=d['actions'][:,:,7]; dec=[]
    for i in range(len(a7)):
        for t in range(L+1,480):
            if wd[i,t]>.07 and (a7[i,t-L:t-L+4]>0).all() and a7[i,t-L-1]<0: dec.append(wd[i,t:t+5]-wd[i,t]); break
    dec=np.array(dec); print(n,'finger width change after effective close command, steps 0-4 (mm):',np.round(dec.mean(0)*1e3,2),'n',len(dec))
# static opening commands: concentration by episode
m=te['is_success'].copy(); m[:,:120]=False
for k in range(20):
    if m[k].sum()<20: continue
    o=te['obs'][k][m[k]].astype(float).copy(); o[:,31:45]=0; o[:,58:60]=0; y=pre_out(W,o)[:,7]; y2=pre_out(Wn,o)[:,7]
    print('target seed',s[k],'succ',int(te['success'][k]),'lifted n',m[k].sum(),'static a7<0 frac %.2f'%(y<0).mean(),'g2c x med %.1f mm'%(np.median(o[:,7])*1e3),'cube z %.3f'%o[:,2].mean())
open('/work/notes.md','a').write('''
Corrections (run 14): spectral-radius prediction of turn 5 FAILED (train 1.44 vs target 1.27; linear radius does not discriminate). Relay test: target period 15.8 observed, 13-19 predicted with delay; delay is the main cause, kp secondary (~20% amplitude). Gripper flips: velocity-driven in target (0.27->0.13), acceleration-driven in training (0.19->0.02). Drops in target follow opening commands (0.46 vs 0.26 base, n=29); in training they do not. Osc rms same for failures/successes (0.105/0.110). Held slip 8x larger in target, friction NOT excluded yet.
Variants tried for output gain: 12 (2 uniform, 4 modal, 6 row) + 2 predictor-only + 2 predictor-combined; cap .30 is a judgement.
''')
```