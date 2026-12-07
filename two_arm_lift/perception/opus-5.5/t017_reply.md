HYPOTHESIS: The target's pot-position sensor has a constant +1 cm world-x bias (plus σ≈2.9 mm white noise). The policy servos its grippers on the biased handle positions, so during the approach both grippers end up about 0.8 cm off in true x (and drift in z) at the moment of closing. That is the main cause of the missed or insecure grasps and the later drops.

The approach analysis confirms the closed-loop mechanism, averaged over all 20 matched pairs. The observed gripper-handle offset relative to training shrinks from +0.88 cm to +0.13-0.18 cm by t=30-35, so the policy converges onto its usual observed set point. The true offset grows from -0.10 to -0.85 cm (robot0) and -0.64 cm (robot1) in x, plus about -0.5 cm in z for robot0. Removing the bias at the input therefore restores exactly the trained geometry. Before building the fix I need a precise and stable bias estimate. I will (a) re-estimate it from all pre-contact steps where the pot is still static (more samples than steps 0-11), giving all three axes with standard errors, and (b) check that it is constant within the episode by fitting the x bias of the reward model in time windows. I will also check that no normalised pot input comes near the ±10 clip, which would break the exactness of a bias-cancelling b0 edit. A constant bias near 0.0098 in all windows would justify a single fixed correction.

```python
# (a) pre-contact static-pot estimate
D_=[]
for i,s in enumerate(seeds_tg):
    tr_p = tr['obs'][s,:,0:3]
    # train pot static window: until train pot moves >0.5mm from t0, and before target's first reach
    mv = np.where(np.linalg.norm(tr_p-tr_p[0],axis=1)>5e-4)[0]; t_mv = mv[0] if len(mv) else 500
    fr = [x for x in tg['phase_first_step'][i,:2] if x>=0]; t_r = min(fr) if fr else 500
    T = min(t_mv, t_r)  # target before its reach (pot not touched)
    D_.append(tg['obs'][i,:T,0:3]-tr_p[0])
Dall=np.concatenate(D_); print('n samples',len(Dall),'bias mean',Dall.mean(0).round(5),'se',(Dall.std(0)/np.sqrt(len(Dall))).round(5),'sd',Dall.std(0).round(5))
from scipy import stats
print('normality test (x after removing mean): ', stats.normaltest(Dall[:,0]-Dall[:,0].mean()).pvalue.round(3), ' kurtosis', stats.kurtosis(Dall,axis=0).round(2))
# (b) windowed bias from reward model
for w0 in range(0,500,100):
    errs=[]
    for bx in np.arange(0.0,0.0201,0.002):
        b=np.array([bx,0,0]); ee=[]
        for e in range(20):
            o=tg['obs'][e]; ph=tg['phases'][e]; r=tg['rewards'][e]
            sl=slice(w0, min(w0+100,499))
            rp=reward_from_obs(o[sl.start+1:sl.stop+1], ph[sl], b); m=~ph[sl,5]
            ee.append(np.abs(rp-r[sl])[m])
        errs.append((bx, np.concatenate(ee).mean(), sum(len(x) for x in ee)))
    bb=min(errs,key=lambda z:z[1]); print('window',w0,'best bx',round(bb[0],3),'err',round(bb[1],5),'n',bb[2])
# (c) clipping margin on pot-derived normalised inputs
Xn = normalize(np.concatenate([tr['obs'].reshape(-1,119), tg['obs'].reshape(-1,119)]))
print('max |x| on pot cols', np.abs(Xn[:,POSC]).max().round(2), ' fraction of any clipped input overall', (np.abs(Xn)>=NORM['clip_obs']-1e-6).mean().round(5))
```