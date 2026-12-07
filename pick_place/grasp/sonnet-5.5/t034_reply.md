HYPOTHESIS: The target gripper is ~2.5-3x slower and lags each command reversal. The policy starts its final close only at the bottom of the descent and lifts on an arm-momentum schedule a few steps later, so the slow fingers close too late. Small arm-positioning differences, from reading the lagging finger state, add to it.

Run 33 rules out the velocity rescale as the main fix. At k = 2.5 it changes the gripper command sign in only 3% of target approach states and the hand motion by ~0.4 mm/step. It maps the target's ±0.041 m/s cap onto the training's extreme values but leaves timing unchanged.

The remaining cause-level lever that touches only the gripper output is anticipation: start closing as soon as the fingers are around the carton, rather than at the bottom. Geometrically that is when the carton centre is less than ~7 cm below the grip site along the approach axis (fingertips past the carton top) and aligned laterally. Whether that gains enough time depends on how many steps the hand spends between "fingers around the carton" and lift onset. I'll measure that window in training (first step with offset z < 0.07, |x| < 0.04, |y| < 0.03 → grasp onset) and in the target (same → lift start). I'll also check training grasp outcomes against grasp height, to see whether grasping ~2 cm higher on the carton is safe. A typical window of ≥ 8 steps would make anticipation viable; ~2-4 steps would rule it out.

```python
def window_stats(o, a, P, pfs, label):
    out=[]
    for e_ in range(o.shape[0]):
        m2e=o[e_,1:,0:3]  # m2e for state t is at t+1
        aligned=(m2e[:,2]<0.07)&(m2e[:,2]>0.0)&(np.abs(m2e[:,0])<0.04)&(np.abs(m2e[:,1])<0.03)&(o[e_,:-1,8]<-0.04)
        idx=np.where(aligned)[0]
        if len(idx)==0: continue
        t_al=idx[0]
        # lift start: first step after t_al where eef z rises > 3 mm over 2 steps
        ez=o[e_,:,51]; tl=-1
        for t in range(t_al, 497):
            if ez[t+2]-ez[t]>0.004: tl=t; break
        g=pfs[e_,1]
        out.append((t_al, tl, g, tl-t_al if tl>=0 else -1, g-t_al if g>=0 else -999))
    out=np.array(out)
    w=out[:,3]; print(label, 'n', len(out), 'steps aligned->lift start: median', np.median(w[w>=0]), 'p10', np.percentile(w[w>=0],10), 'p90', np.percentile(w[w>=0],90))
    return out
wt=window_stats(tr['obs'],tr['actions'],tr['phases'],tr['phase_first_step'],'train')
wg=window_stats(obs_t,act_t,tg['phases'],tg['phase_first_step'],'target')
print('target per-episode (t_aligned, t_lift, grasp step, window):', [ (seeds[i],)+tuple(int(x) for x in wg[i]) for i in range(len(wg))] if len(wg)==20 else wg[:,:4])
# training grasp outcome vs m2e z at grasp onset
zg=np.array([tr['obs'][k,grasp_on[k]+1,2] for k in range(100) if grasp_on[k]>=0]); succ=np.array([tr['success'][k] for k in range(100) if grasp_on[k]>=0])
for lo,hi in [(-0.01,0.035),(0.035,0.05),(0.05,0.06),(0.06,0.08)]:
    mm=(zg>=lo)&(zg<hi); print(f'train grasp z offset [{lo},{hi}): n={mm.sum()} success {succ[mm].mean() if mm.any() else np.nan:.2f}')
```