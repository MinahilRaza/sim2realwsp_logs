HYPOTHESIS: the stiff target contact converts imprecise approaches into failures (finger landing on the corner of a yawed cube → wedge; off-centre squeeze → push-out), whereas the soft training contact absorbed them; after a loss, out-of-distribution cube quaternions freeze the policy.

The previous block failed only because in some episode the close onset (finger separation < 0.075) occurs before the eef reaches z = 0.85, making the tilt window empty; I will guard the window and rerun the same analysis of lateral offset at descent / at close onset versus first-attempt outcome.

```python
def first_attempt(R,i):
    O=R['obs'][i]; A=R['actions'][i]; s=R['is_success'][i]
    z=O[:,47]; t85 = int(np.argmax(z<0.85))
    off85 = np.linalg.norm(O[t85,7:9])
    sep=O[:,56]-O[:,57]; tc = int(np.argmax((sep<0.075)&(np.arange(500)>60)))
    offc = np.linalg.norm(O[tc,7:9]); dzc = O[tc,9]
    yaw = np.degrees((yaw_of(O[tc,3:7])-yaw_of(O[tc,48:52]))%(np.pi/2))
    lifted = bool(s[tc:tc+40].any())
    lo,hi = min(t85,tc), max(t85,tc)+5
    tiltmax = max(tilt_of(O[t,3:7]) for t in range(lo, hi))
    return dict(t85=t85, off85=round(off85,4), tc=tc, offc=round(offc,4), dzc=round(dzc,3), relyaw=round(yaw,0), tilt_pre=round(tiltmax,0), lifted40=lifted, succ=bool(R['success'][i]), nlift=int(s.sum()))
rows=[dict(env='tr',ep=i,**first_attempt(tr,i)) for i in range(100)]+[dict(env='tg',ep=i,**first_attempt(tg,i)) for i in range(20)]
fa=pd.DataFrame(rows)
print(fa[fa.env=='tg'].to_string(index=False))
ftr=fa[fa.env=='tr']
print('TRAIN: lifted within 40 steps of close:', ftr.lifted40.mean(), ' offset at z=0.85 mean', ftr.off85.mean().round(4), ' offset at close mean', ftr.offc.mean().round(4))
print(ftr.groupby('lifted40')[['off85','offc','relyaw','tilt_pre']].mean().round(3))
print(ftr.groupby(pd.cut(ftr.off85,[0,0.005,0.01,0.015,0.02,0.05]))['lifted40'].agg(['mean','count']))
print(ftr.groupby(pd.cut(ftr.relyaw,[0,15,30,45,60,75,90]))[['lifted40','succ']].agg(['mean','count']))
```