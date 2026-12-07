HYPOTHESIS: The policy's lateral gain is too low for the reduced clearance. Scaling the g2c y reading raises the y-correction, but it also raises a_grip in the approach (+0.12 mean, up to +0.4 at m=2). That is dangerous if a_grip is near zero, because robosuite closes the gripper on sign(a_grip).

The y-slope response is clear: the commanded y-velocity slope against g2c y goes from about 0 to +0.015 at m=1.5 and +0.025 at m=2. The gripper side effect is the concern. The approach a_grip values in the recorded episodes sit at −0.2 to −0.5, so a +0.3 shift could flip the sign and close the fingers above the cube. I will quantify (1) how many approach steps flip sign for each m, (2) where in time and in gy the a_grip shift occurs, and (3) which layer-1 units carry that shift compared with the joint-action shift, to see whether the two can be separated. If flips are rare and confined to the last phase of the approach, scaling stays viable. If they are common, I need an output-side alternative.

```python
Wm2 = scaled_W(Wc, 8, 2.0); Wm15 = scaled_W(Wc, 8, 1.5)
for nm,O,A0 in (('train',Otr,A0_tr),('target',Otg,A0_tg)):
    for m,Wm in ((1.5,Wm15),(2.0,Wm2)):
        Am = acts(Wm,O)
        ap = np.zeros(A0.shape[:2],bool); ap[:,0:100]=True
        flip_close = ((A0[...,7]<=0)&(Am[...,7]>0))&ap
        flip_open  = ((A0[...,7]>0)&(Am[...,7]<=0))&ap
        # when close-flips occur
        ts = np.where(flip_close)[1]
        print(nm,m,'close-flips in t<100:',flip_close.sum(),'of',(ap&(A0[...,7]<=0)).sum(),' open-flips:',flip_open.sum(),
              ' flip t-hist(0-20,20-40,..):',np.histogram(ts,bins=[0,20,40,60,80,100])[0])
# where is dA_grip big? vs t and vs gy (train, m=2)
Am = acts(Wm2,Otr); dA = Am-A0_tr
for lo,hi in ((0,10),(10,30),(30,50),(50,70),(70,90),(90,110),(110,150),(150,500)):
    sl=slice(lo,hi)
    print(f't {lo}-{hi}: dA_grip mean {dA[:,sl,7].mean():+.3f} sd {dA[:,sl,7].std():.3f}; |gy| mean {np.abs(Otr[:,sl,8]).mean():.4f}; A0_grip mean {A0_tr[:,sl,7].mean():+.2f}; mean|dA joints| {np.abs(dA[:,sl,:7]).mean(axis=(0,1)).round(3)}')
gy = Otr[:,:100,8].ravel(); dg = dA[:,:100,7].ravel()
print('corr(dA_grip, gy)', np.corrcoef(gy,dg)[0,1], ' corr with |gy|', np.corrcoef(np.abs(gy),dg)[0,1])
b = np.digitize(gy,[-0.03,-0.015,-0.005,0.005,0.015,0.03]); print([ (i, round(dg[b==i].mean(),3), int((b==i).sum())) for i in range(7)])
```