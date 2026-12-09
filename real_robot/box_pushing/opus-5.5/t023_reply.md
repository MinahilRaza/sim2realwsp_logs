HYPOTHESIS: The target's per-component ±0.15 cap acts nonuniformly. Saturated components (vy, wz) are halved while unsaturated ones (often vx, sometimes wz) pass unchanged, which distorts the curvature and direction of the policy's walking primitives: orbit radius = vy/wz, approach rate relative to orbit, push direction. Together with the extra lag, the robot follows warped paths around the box, overshoots and repeats manoeuvres.

The target-8 timeline shows the time sink. The robot repeatedly circles the box at about 1-1.4 m radius (e.g. t = 54-66 s: commands (-0.1, +1.0, -0.4) → executed vy = 0.15 (halved), wz = -0.12 (unchanged), i.e. orbit radius 1.25 m instead of the intended 2.5 m). Its brief contacts move the box a few cm, sometimes over-rotating it (e from +14° to -58°). Training rollout 8 did the same task in 9 s with a single sweep. Next I will quantify how often the cap distorts the command direction in the recorded target data. For each step I will compute the per-component ratio of executed to intended command, and the fraction of steps where the ratios differ by more than 1.5×. I will also report the distortion of the orbit radius |vy|/|wz|. If a large share of steps (say > 30%) has strongly nonuniform scaling, the direction distortion is a major mechanism. A uniform output rescaling (halving the velocity rows, with matching compensation of the last_action input) would then remove it while keeping the network's internal state unchanged.

```python
def ratios(A):
    a=np.clip(A[:,:3],-1,1)*0.3
    ex=np.clip(a,-0.15,0.15)
    with np.errstate(invalid='ignore', divide='ignore'):
        r=np.abs(ex)/np.abs(a)
    return a, ex, r
for lab,A in [('target',Atg),('train',Atr)]:
    a,ex,r=ratios(A)
    m=(np.abs(a)>0.03).all(1)   # all components non-trivial
    rr=r[m]; spread=rr.max(1)/rr.min(1)
    print(lab,'steps with all |cmd|>0.03:',m.mean().round(3),' frac spread>1.5:',(spread>1.5).mean().round(3),' median spread', np.median(spread).round(2))
    # orbit radius distortion where |vy|>0.05 & |wz|>0.05
    m2=(np.abs(a[:,1])>0.05)&(np.abs(a[:,2])>0.05)
    R_int=np.abs(a[m2,1])/np.abs(a[m2,2]); R_ex=np.abs(ex[m2,1])/np.abs(ex[m2,2])
    print('   orbit radius executed/intended: percentiles 10/25/50/75/90', np.percentile(R_ex/R_int,[10,25,50,75,90]).round(2), ' frac !=1 (>10%):', (np.abs(R_ex/R_int-1)>0.1).mean().round(3))
    m3=(np.abs(a[:,0])>0.03)&(np.abs(a[:,1])>0.05)
    print('   vx/vy ratio executed/intended pct 10/50/90', np.percentile((np.abs(ex[m3,0])/np.abs(ex[m3,1]))/(np.abs(a[m3,0])/np.abs(a[m3,1])),[10,50,90]).round(2))
```