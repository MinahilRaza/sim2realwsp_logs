HYPOTHESIS: the target pot is larger in body (wall at ±8.4 cm, rim and loop tops 2.8 cm higher) and its handles sit 1.4 cm farther out. The open-loop descent with slow lateral feedback brings a finger pad down on the raised rim or loop before the gripper is positioned to straddle a bar.

The geometric contact check validates well as a screening criterion. It predicts every one of the 20 recorded target stalls and 36 of 38 training stalls. When it predicts no landing, a stall almost never happens: 0 of 12 in the target, 2 of 126 in training. When it does predict one, about half (training) to 70% (target) actually stall. So "no predicted landing" is a reliable sign of a clean approach. Recorded clean fractions are 30% of arm-approaches in the target vs 63% in training. I'll now combine the check with the surrogate on all 100 starts in each geometry. A surrogate rollout is "clean" if the grip site passes below the obstacle top with no pad landing on the rim or loop. I'll first confirm the original policy reproduces the recorded clean rates, then measure the two levers found so far (lateral-reading gain k, shoulder drive reduction D) alone and in a few combinations.

```python
def surrogate_clean(Wd, init, W, T=90, b=0.009):
    Osim,Asim=surrogate_rollout(Wd, init, T=T)
    N=len(init); out=np.zeros((N,2),dtype=int)  # 1 clean, 0 landing, -1 never descends
    tland=np.full((N,2),-1)
    for r in (0,1):
        for n in range(N):
            O=Osim[:,n]; tl=predict_landing(O,r,W,b)
            top=O[:,2]+W; below=np.where(O[:,56 if r==0 else 106]<top-0.005)[0]
            tb=int(below[0]) if len(below) else 10**6
            if tl>=0 and tl<tb: out[n,r]=0; tland[n,r]=tl
            elif tb<10**6: out[n,r]=1
            else: out[n,r]=-1
    return out,tland
def rep(out,label):
    c=(out==1); print(f'{label}: clean r0 {c[:,0].mean():.2f} r1 {c[:,1].mean():.2f} both {c.all(1).mean():.2f} | landing {(out==0).mean():.2f} | never-descend {(out==-1).mean():.2f}')
o,_=surrogate_clean(Wt,init_tr,0.07); rep(o,'ORIGINAL train geom')
o,_=surrogate_clean(Wt,init_tg,0.084); rep(o,'ORIGINAL target geom')
o,_=surrogate_clean(Wt,init_tg[[idx[int(s)] for s in seeds_tg]],0.084); rep(o,'ORIGINAL target geom, 20 recorded seeds')
```