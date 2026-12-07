HYPOTHESIS: the target environment applies every action exactly 2 control steps late (lag-2 R² = 0.999–1.000, like lag 0 in training), and the arm's response per action may also be stronger (about 1.2x initial velocity); the policy's fast loops therefore act late and overshoot.

Lag 2 fits the target as exactly as lag 0 fits training. The target lag is also sharp: lags 1 and 3 only reach about 0.93. At t=3 the target velocity is about 1.20x the training velocity at t=1 for all joints, while the acceleration is only about 1.12x, so there seems to be a second change in gain or damping. I will compare fitted coefficients (action gain, velocity decay, offsets) using the same phases and all joints. I will also test the gripper response, gravity droop, and the Cartesian outcome statistics.

```python
def fit(ob,ac,lag,t0,t1,extra=False):
    X,Y=feats(ob,ac,lag,t0,t1); 
    B,_,_,_=np.linalg.lstsq(X,Y,rcond=None); R=Y-X@B
    return B,R
for rng in [(5,40),(5,15),(15,40),(40,70)]:
    Bt,Rt=fit(tr['obs'],tr['actions'],0,*rng); Bg,Rg=fit(T,At,2,*rng)
    print('range',rng)
    print(' own-action gain train',np.diag(Bt[:7]),'\n                 target',np.diag(Bg[:7]),' ratio',np.diag(Bg[:7])/np.diag(Bt[:7]))
    print(' own-vel decay  train',np.diag(Bt[7:14]),'\n                target',np.diag(Bg[7:14]))
    print(' offset train',Bt[14],' target',Bg[14])
    # apply the train model to target
    X,Y=feats(T,At,2,*rng); P=X@Bt
    print(' train model on target: slope',[(np.polyfit(P[:,j],Y[:,j],1)[0]).round(3) for j in range(7)],'rms err',np.sqrt(((Y-P)**2).mean(0)),'own-fit rms',np.sqrt((Rg**2).mean(0)))
# first response ratio per joint (from rest)
r=T[:,3,31:38]/O[:,1,31:38]; print('first response ratio median',np.median(r,0),'iqr',np.percentile(r,75,axis=0)-np.percentile(r,25,axis=0))
r=T[:,3,38:45]/O[:,1,38:45]; print('first acc ratio median',np.median(r,0))
r=(T[:,3,10:17]-T[:,2,10:17])/(O[:,1,10:17]-O[:,0,10:17]); print('first displacement ratio',np.median(r,0))
print('arm sag before first action: target q(2)-q(0)',(T[:,2,10:17]-T[:,0,10:17]).mean(0))
```

```python
# gripper response: step from rest, and closing speed later
for t in range(0,10): print(t,'train a7',Aa[:,t,7].mean().round(3),'tgt a7',At[:,t,7].mean().round(3))
```