HYPOTHESIS: The 2-step action delay (with halved stiffness) changes the policy's fast closed-loop behaviour. In training, a period-2 dither in both arm and gripper commands averages out; in the target, the commands instead oscillate slowly (period about 12 steps) with runs of same-sign gripper commands. Because the gripper integrates sign(a7), those runs may loosen the grip during hold, and together with the early, high grasp this causes low holds, slips and drops.

The finer eigen-analysis shows the linear model cannot separate the environments' slow modes: a slow mode with |λ| ≈ 1.09 exists for both plants, and removing any single input group changes it only slightly. The real difference is that the delay removes the Nyquist dither (target max |λ| equals the slow mode), so the per-state linear model is too crude to explain the observed period-12 wobble. I'll go back to the data on the mechanism that matters for success: the grip. robosuite's Panda gripper moves its finger target by a fixed increment per step according to sign(a7), clipped to [-1, 1], so long runs of negative a7 during hold reduce the squeeze. I'll reconstruct this integrated finger target from the recorded a7 signs (with delay 0 in training, 2 in target), and compare across episodes the hold-phase negative-run lengths, the time spent below full squeeze, and the relation to slips and failures. If target holds show frequent long negative runs that loosen the grip, especially in the failed and slipping episodes, the gripper channel's slow oscillation is a direct failure mechanism.

```python
def grip_target(a7, delay, speed=0.01):
    g=np.zeros(len(a7)+1); cur=-1.0
    for t in range(len(a7)):
        src=t-delay
        sgn=np.sign(a7[src]) if src>=0 else -1.0
        cur=np.clip(cur+2*speed*sgn*0.5*2,-1,1) if False else np.clip(cur+speed*sgn,-1,1)
        g[t+1]=cur
    return g
def run_lengths(x):
    runs=[];c=0
    for v in x:
        if v: c+=1
        else:
            if c: runs.append(c); c=0
    if c: runs.append(c)
    return runs
rows=[]
for nm,d,dl in [('tr',tr,0),('tg',tg,2)]:
    for e in range(20):
        o=d['obs'][e]; a7=d['actions'][e][:,7]; z=o[:,2]
        tl=np.argmax(z>0.84) if (z>0.84).any() else None
        g=grip_target(a7,dl)
        if tl is None: rows.append(dict(env=nm,ep=e)); continue
        hold=slice(tl+10,500)
        neg=a7[hold]<0; runs=run_lengths(neg)
        rows.append(dict(env=nm,ep=e,frac_neg=neg.mean().round(3),max_negrun=max(runs) if runs else 0,
                         n_runs_ge3=sum(r>=3 for r in runs),g_min=g[hold].min().round(3),g_mean=g[hold].mean().round(3),
                         frac_g_below_0_9=(g[hold]<0.9).mean().round(3),z_end=z[-1].round(3),z_min_hold=z[hold].min().round(3),succ=bool(d['success'][e])))
Gd=pd.DataFrame(rows); print(Gd.to_string())
```