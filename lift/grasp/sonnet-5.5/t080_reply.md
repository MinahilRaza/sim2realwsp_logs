HYPOTHESIS: the target-specific failure family is the persistent "pinched, tilted or high, but not lifting" fixed point. In the target the pinched-tilted states last on average 160 steps per episode (636 steps over 4 episodes) with anti-lift arm actions (cosine −0.4 to −0.85), while in train they last about 23 steps per episode, with the policy lifting out of them (cosine ≈ +0.3). In train, ep 16 and ep 18 escaped only because the policy happened to open and reclose.

Because the gripper command is integrated, a short negative a7 blip cannot release a cube (it takes about 5 consecutive negative steps), but a persistent negative a7 releases it. So a gate that fires on "cube low, fingers closed on something" releases the cube only if the state persists. That makes it a built-in persistence test.

I need to check what separates persistent stuck-grasp states from the transient states of normal closing and lifting. I'll label states by run length (a run of at least 40 consecutive steps with the cube unlifted and fs in 25–65) and compare features: tilt, arm and finger speeds, cube z, gz and fs.

```python
def runs_mask(cond, minlen=40):
    out=np.zeros_like(cond)
    for e in range(cond.shape[0]):
        c=cond[e]; t=0
        while t<len(c):
            if c[t]:
                s=t
                while t<len(c) and c[t]: t+=1
                if t-s>=minlen: out[e,s:t]=True
            else: t+=1
    return out
def classify(O, name):
    fs=(O[...,56]-O[...,57])*1000
    cond=(O[...,2]<0.83)&(fs>25)&(fs<65); cond[:,:100]=cond[:,:100]&False   # after step 100
    persist = runs_mask(cond,40)
    # transient: same condition but not in long runs
    trans = cond&~persist
    return persist, trans, fs
ps_tr, tr_tr, fs_tr_ = classify(TR_O,'tr'); ps_tg, tr_tg, fs_tg_ = classify(TG_O,'tg')
print('persistent states: train', ps_tr.sum(), 'eps', np.where(ps_tr.any(1))[0].tolist(), '| target', ps_tg.sum(), 'eps', np.where(ps_tg.any(1))[0].tolist())
print('transient (same cond, short runs): train', tr_tr.sum(), 'target', tr_tg.sum())
def feats(O, m):
    o=O[m]; x=normalize(o)
    return pd.DataFrame(dict(tilt=tilt_deg(o[:,3:7]), cz=o[:,2], fs=(o[:,56]-o[:,57])*1000, gz=o[:,9]*100, jv=np.abs(o[:,31:38]).sum(1), ja=np.abs(o[:,38:45]).sum(1),
                             fv=np.abs(o[:,58])+np.abs(o[:,59]), qx=o[:,3], qy=o[:,4]))
P = pd.concat([feats(TR_O,ps_tr).assign(g='persist'), feats(TG_O,ps_tg).assign(g='persist')])
T = pd.concat([feats(TR_O,tr_tr).assign(g='trans'), feats(TG_O,tr_tg).assign(g='trans')])
print('PERSISTENT medians / pcts'); print(P.drop(columns='g').describe(percentiles=[.1,.5,.9]).loc[['10%','50%','90%']].round(3).to_string())
print('TRANSIENT'); print(T.drop(columns='g').describe(percentiles=[.1,.5,.9]).loc[['10%','50%','90%']].round(3).to_string())
# per persistent episode summary
for nm_,O,ps in (('tr',TR_O,ps_tr),('tg',TG_O,ps_tg)):
    for e in np.where(ps.any(1))[0]:
        f=feats(O[e:e+1],ps[e:e+1]); print(nm_,e,'n',len(f),'t range',int(np.argmax(ps[e])),'tilt med %.1f fs %.1f gz %.2f jv %.3f'%(f.tilt.median(),f.fs.median(),f.gz.median(),f.jv.median()))
```