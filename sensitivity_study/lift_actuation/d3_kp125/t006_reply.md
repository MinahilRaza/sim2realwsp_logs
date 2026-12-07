HYPOTHESIS: The target adds a 3-control-step (150 ms) action delay to all 8 channels, plus about 22% stronger arm actuation per unit of action (a stiffer controller). Both reduce the stability margin of the policy's closed loop, so it overshoots, oscillates and loses the grasp or the lift.

The first-displacement test is clean: the target step-4 displacement equals the training step-1 displacement times 1.22 in all 7 joints (1.219 to 1.229), and the multi-lag fit puts all the weight on a[t-3] (about 0.0031 per unit versus 0.0025 in training). The gripper opening profile is identical to training but shifted by 3 steps. So the cause has two parts: a delay of exactly 3 steps, and an arm gain of 1.22 that is the same for all joints (it could come from a stiffer joint controller, since the dv/dv decay also drops from 0.44 to 0.40, which a pure action rescaling would not do). Next I will look at how the failing episodes fail, and whether the policy saturates (a scaling of W2 would not act on saturated actions). I will print the key signals of a failing and a successful episode: gripper command, finger opening, eef height, cube height and lateral error, and the saturation fraction.

```python
def summ(e):
    s=idx[e]; o=tg['obs'][e]; a=tg['actions'][e]; ot=tr['obs'][s]; at=tr['actions'][s]
    print('seed',s,'success',bool(tg['success'][e]))
    for t in list(range(0,121,10))+list(range(130,500,30)):
        g=o[t,56]-o[t,57]; gt=ot[t,56]-ot[t,57]
        print(t,'| TG gtc',np.round(o[t,7:10],3),'cubez',round(float(o[t,2]),3),'eefz',round(float(o[t,47]),3),'open',round(float(g),3),'a7',round(float(a[t,7]),2),'|a|arm',round(float(np.abs(a[t,:7]).mean()),2),' || TR gtc',np.round(ot[t,7:10],3),'cubez',round(float(ot[t,2]),3),'open',round(float(gt),3),'a7',round(float(at[t,7]),2))
summ(0+idx.index(1)); 
print('sat frac per arm dim train',np.round((np.abs(tr['actions'])>0.99).mean((0,1)),2),'target',np.round((np.abs(tg['actions'])>0.99).mean((0,1)),2))
```

```rollout
```
```