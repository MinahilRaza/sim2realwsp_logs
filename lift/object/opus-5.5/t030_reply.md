HYPOTHESIS: The target cube is larger and much heavier. Of the policy's ~0.06-0.07 lift deficit while carrying, the extra weight accounts for ~0.069 (load), and the wider finger reading caused by the bigger cube accounts for ~0.045. Against the height-feedback gain of ≈0.15/cm, these add up to the observed ~0.9 cm sag.

Moving all carry inputs to training means reproduces the full lift gap (−0.063), and the attribution is clear. The gripper_qpos reading alone accounts for +0.045 of lift (target fingers ~6-8 mm wider per finger while carrying). The rest is the sag itself (positions/joints: −0.095 combined) plus small orientation terms. So E1 (exact extra weight) fixes about half of the sag, and the finger-reading effect is the other half. How much of it to compensate matters only if residual margins are small, so next I will quantify the success margins. Per episode, I will compare the mean carry height, the step-to-step fluctuation (sd over the last 150 steps) and the final-step cube z in both environments, and count how many target episodes would cross 0.84 with a +0.44 cm vs a +0.9 cm rise. If fluctuations are ~2-3 mm, E1 alone leaves several episodes within one sd of the threshold, which would argue for also compensating the finger-reading deficit.

```python
def margins(D,nE):
    rows=[]
    for e in range(nE):
        o=D['obs'][e]; cz=o[350:,2]
        rows.append(dict(ep=e,mean_last150=cz.mean(),sd_last150=cz.std(),min_last150=cz.min(),final=o[-1,2],succ=D['success'][e]))
    return pd.DataFrame(rows)
mt=margins(tr,100); mg=margins(tg,20)
print('train: final z quantiles',np.percentile(mt.final,[5,10,25,50]).round(4),' sd_last150 median %.4f'%mt.sd_last150.median())
print('target: final z quantiles',np.percentile(mg.final,[5,10,25,50]).round(4),' sd_last150 median %.4f'%mg.sd_last150.median())
print(mg.round(4).to_string())
for rise in [0.0,0.0044,0.006,0.009]:
    print('rise %.4f: target eps with final>0.84: %d/20 ; with mean_last150-1sd>0.84: %d/20'%(rise,((mg.final+rise)>0.84).sum(),((mg.mean_last150-mg.sd_last150+rise)>0.84).sum()))
```