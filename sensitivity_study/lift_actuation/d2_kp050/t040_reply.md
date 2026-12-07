HYPOTHESIS: The 2-step action delay destabilises the policy's arm feedback loops (oscillatory mode unstable in 81-89% of target states vs 14-54% for training, where the period-2 dither dominates instead); the arm wobble, through the joint_vel → gripper pathway, causes early close flickers (grasp too high) and "open" runs during hold (slips and drops). Uniformly reducing the arm action gain restores the stability margin without moving any set point.

Arm output scaling gives a monotone stability gain in the target model. The median oscillatory |λ| goes 1.03-1.08 (k = 1) → 1.01-1.02 (0.8) → 0.95-0.98 (0.7) → 0.93-0.95 (0.6) → 0.89-0.92 (0.5), and the fraction of unstable states falls from about 85% to 61%, 12-42%, 0-16% and 0-1%. In training, where no slow wobble is observed, the original hold mode sits at 1.027, so the model's threshold is not exact and a margin below 1 is warranted. That points to k in the 0.5-0.6 range, at the cost of a slower arm. Before choosing I need to confirm the second half of the mechanism in the approach phase: that the early close flickers during descent are also driven by the arm oscillation via the velocity inputs, as during hold. I'll attribute a7 fluctuations during the descent (gz from -5 to -1 cm, fingers open) to input groups in target and training. A dominant joint_vel contribution in the target would mean stabilising the arm should also restore later, lower closing.

```python
def descent_states(d, e):
    o=d['obs'][e].astype(np.float64); op=o[:,56]-o[:,57]; gz=o[:,9]*100; xy=np.linalg.norm(o[:,7:9],axis=1)
    tl=np.argmax(o[:,2]>0.84) if (o[:,2]>0.84).any() else 300
    idx=[t for t in range(5,min(tl,300)) if -5<gz[t]<-1 and xy[t]<0.04 and op[t]>0.075]
    return o[idx]
for nm,d,eps in [('target',tg,range(20)),('train',tr,range(20))]:
    stats={g:[] for g in gl}; tot=[]; sds=[]
    for e in eps:
        O=descent_states(d,e)
        if len(O)<8: continue
        a7,cb=group_contrib(Worig,O,gl); a7c=a7-a7.mean(); sds.append(a7.std())
        for g in gl: stats[g].append(((cb[g]**2).mean()/(a7c**2).mean(), np.corrcoef(cb[g],a7c)[0,1] if cb[g].std()>0 else 0))
        tot.append(np.corrcoef(sum(cb.values()),a7c)[0,1])
    print(nm,'n eps',len(sds),'mean within-descent sd of pre-a7',np.mean(sds).round(3),'lin fidelity',np.mean(tot).round(3))
    print(pd.DataFrame({g:np.nanmean(stats[g],0) for g in gl},index=['var_ratio','corr']).T.round(3).to_string())
```