HYPOTHESIS: the target environment corrupts only the cube-position sensor (+1.00 cm x-bias, 3 mm white noise); the bias shifts the policy's grasp in −x of its learned set point into the region (true hold offset < −2 cm) where grasps become edge/diagonal and slip, while the noise adds zero-mean command jitter that the slow joint controller largely filters.

Noise alone flips the sign of the gripper command in only 2–3% of grasp/hold steps (the policy itself flips it in ~20% of hold steps and still holds), so the noise is a minor factor; the perceived-shift transfers to the true grasp offset with a ratio of about 0.6–0.7 (paired mean −0.67 cm for a 1 cm perceived shift). Finger width degrades monotonically below about −1.5 cm offset and is flat on the positive side up to +1.5 cm, so the exact de-biasing restores the training grasp distribution. Before deciding whether anything beyond the exact correction is warranted, I will (a) verify the bias is a constant offset rather than a scale error (regress target−train reading on true cube x), (b) check target episode 11, the one failure not explained by the x-offset, by comparing its gripper-command statistics with the training run, and (c) check whether zero-mean noise produces any systematic (mean) action change through the network's nonlinearity.

```python
# (a) offset vs scale: per-episode bias vs true cube x/y
bx = (obs_tg[:,10:70,0]-obs_tr[:20,10:70,0]).mean(axis=1); truex = obs_tr[:20,10:70,0].mean(axis=1); truey = obs_tr[:20,10:70,1].mean(axis=1)
print('slope of bias_x vs true x:', np.polyfit(truex, bx, 1).round(4), ' vs true y:', np.polyfit(truey, bx, 1).round(4), ' corr:', np.corrcoef(truex,bx)[0,1].round(3))
# (b) ep 11: a7 stats during the lifted phase, train vs target
for name,A,S in [('train',act_tr,tr['is_success']),('target',act_tg,tg['is_success'])]:
    idx=np.where(S[11])[0]; a7=A[11,idx[0]:idx[-1],7]
    print(name,'ep11 lifted', idx[0], idx[-1], 'a7 mean %.3f frac<0 %.3f frac<-0.3 %.3f'%(a7.mean(), (a7<0).mean(), (a7<-0.3).mean()))
# all target eps: frac a7<0 during lift vs train
fr=[]
for e in range(20):
    for name,A,S in [('tr',act_tr,tr['is_success']),('tg',act_tg,tg['is_success'])]:
        idx=np.where(S[e])[0]; a7=A[e,idx[0]:idx[-1],7]; fr.append((e,name,(a7<0).mean()))
frd=pd.DataFrame(fr,columns=['ep','env','frac_neg']).pivot(index='ep',columns='env',values='frac_neg'); print(frd.round(3).T)
# (c) systematic action change from zero-mean noise (train obs, 5 seeds)
md=[]
for s in range(5):
    rng=np.random.default_rng(10+s); n=rng.normal(0,0.0029,size=obs_tr.shape[:2]+(3,))
    On=obs_tr.copy(); On[...,0:3]+=n; On[...,7:10]+=n
    md.append((act(W,On)-act(W,obs_tr))[:,150:450].mean(axis=(0,1)))
print('mean action change due to noise (hold):', np.mean(md,axis=0).round(4))
md=[]
for s in range(5):
    rng=np.random.default_rng(20+s); n=rng.normal(0,0.0029,size=obs_tr.shape[:2]+(3,))
    On=obs_tr.copy(); On[...,0:3]+=n; On[...,7:10]+=n
    md.append((act(W,On)-act(W,obs_tr))[:,0:120].mean(axis=(0,1)))
print('mean action change due to noise (reach+grasp):', np.mean(md,axis=0).round(4))
```