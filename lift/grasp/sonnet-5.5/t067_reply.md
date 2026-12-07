HYPOTHESIS: premature closing, with the eef still more than about 1.5 cm above the cube centre, is the common root of the failures. It produces both the high or tilted grasps (target eps 6 and 16, train 18 and 67) and probably the stuck "closed on nothing" states, since a miss leaves the cube knocked and tilted. The data already show that the gripper command is sign-driven, because the closing speed is −5.7 mm/step whatever the magnitude of a7. So the fix concerns when a7 first turns positive, not how strong it is.

To check this, I'll list the closing height gz and the lateral offset at closing for every failed or stuck episode in train and target, and compare with the distribution over all episodes. If closing at gz < −1.5 cm precedes nearly all stuck and failed episodes, and rarely the clean ones, delaying the close is the right place to intervene.

```python
fail_tr = [e for e in range(100) if (not TR_S[e]) or (ci_tr.delay[e]>25) or (ci_tr.delay[e]<0)]
print('TRAIN episodes with fail or non-clean grasp:')
print(ci_tr.loc[fail_tr, ['ep','t_close','gx','gy','gz','succ','first_lift']].round(1).to_string())
stuck_eps = [22,57,65,89]
print('stuck train eps gz at close:', ci_tr.loc[stuck_eps, ['ep','gx','gy','gz','t_close']].round(1).values.tolist())
print('target eps 6,15,16,18 gz at close:', ci_tg.loc[[6,15,16,18], ['ep','gx','gy','gz','t_close']].round(1).values.tolist())
# P(not clean) as function of gz at close, pooled train+target
pool = pd.concat([ci_tr[['gz','gy','clean','succ']], ci_tg[['gz','gy','clean','succ']]])
pool['stuck'] = False
for e in stuck_eps: pool.loc[pool.index==e,'stuck']=False
bins=[-10,-3,-2,-1.5,-1,-0.5,0,1,5]
pool['bin']=pd.cut(pool.gz,bins)
print(pool.groupby('bin',observed=True).agg(n=('clean','size'), clean=('clean','mean'), succ=('succ','mean')).round(2).to_string())
# same for train only, 100 eps, with 'final success'
tmp = ci_tr.copy(); tmp['bin']=pd.cut(tmp.gz,bins)
print(tmp.groupby('bin',observed=True).agg(n=('clean','size'), clean=('clean','mean'), succ=('succ','mean')).round(2).to_string())
# how long does the descent still need at gz<-1.5: eef z velocity at close time
vz = np.array([ (TR_O[e,int(r.t_close)+1,9]-TR_O[e,int(r.t_close),9])*100 for e,r in ci_tr.iterrows()])
print('gz change per step at close (cm/step): mean %.2f  (gz<-1.5: %.2f)'%(vz.mean(), vz[ci_tr.gz.values<-1.5].mean()))
```