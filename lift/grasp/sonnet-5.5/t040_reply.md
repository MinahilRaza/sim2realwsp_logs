HYPOTHESIS: the gate delays the close by about 4 steps for high closings and about 0 for already-low ones, but a deadlock is possible if the policy's own open-finger descent stops above the gate threshold.

The replay on the actual edited network behaves as designed: train closings more than 15 mm too high drop from 42% to 13%, target from 55% to 10%, and already-low closings are delayed by only 0.6 steps. The remaining worry is that the replay used the recorded hand path after the original close, during which the closing fingers may have influenced the arm. If the policy's own descent set point with open fingers were above the gate threshold, the hand would hover and never close. I'll test that directly: with fingers forced open, what vertical command does the (original) policy give in states after the original close, binned by hand-cube height, and where does it reach zero?

```python
rows=[]
for e in range(100):
    a=tr['actions'][e]; o=tr['obs'][e]; tc=first_close(a[:,7])
    ts=np.arange(tc-14, tc+20); ob_=o[ts].copy()
    ob_[:,56]=0.0399; ob_[:,57]=-0.0400; ob_[:,58]=0.0; ob_[:,59]=0.0
    act=np.clip(policy_forward(Wd, ob_)[-1],-1,1)
    zc_=zcmd(act); 
    for t_,g_,z_,r_ in zip(ts, o[ts,9]*1000, zc_, ts-tc): rows.append((e,r_,g_,z_))
Z=pd.DataFrame(rows,columns=['ep','rel','gz','zcmd'])
Z['gzbin']=pd.cut(Z.gz,[-60,-30,-20,-15,-10,-6,-3,0,4,10,20])
print(Z.groupby('gzbin',observed=True)['zcmd'].agg(['mean','std','count']).round(2).T)
print('after-close states only (rel>=4):')
Zp=Z[Z.rel>=4]; print(Zp.groupby('gzbin',observed=True)['zcmd'].agg(['mean','count']).round(2).T)
# raw a7 with fingers forced open, at rel>=4 : can the ramp overcome beta?
rows=[]
for e in range(100):
    a=tr['actions'][e]; o=tr['obs'][e]; tc=first_close(a[:,7]); ts=np.arange(tc+4, tc+16); ob_=o[ts].copy()
    ob_[:,56]=0.0399; ob_[:,57]=-0.0400; ob_[:,58]=0.0; ob_[:,59]=0.0
    rows.append(policy_forward(Wd, ob_)[-1][:,7])
RA=np.array(rows); print('raw a7 (fingers open cf) at tc+4..tc+15: mean per step', RA.mean(0).round(2), ' 10th pct', np.percentile(RA,10,axis=0).round(2))
```