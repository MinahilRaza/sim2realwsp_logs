HYPOTHESIS: The target's ±0.15 per-component velocity limit (half of the trained ±0.3) slows the robot and distorts its commanded direction. The resulting time loss accumulates over the whole task, not only in a final settling phase.

The at_goal table shows that settling at the goal is not the dominant problem. Most target rollouts first reach at_goal very late (e.g. 3000-5000 steps), and only some (2, 5, 12, 15) have many brief visits before the 1 s hold. So time is lost earlier, while the box is pushed and turned towards the goal. I will now compare progress in both environments: the time for the max corner error to first drop below 0.5/0.3/0.15/0.08 m, the fraction of time the box actually moves, the fraction of time near the box, and the box speed while moving. If the target box moves at roughly half the training speed and progress is uniformly slower, the velocity cap explains it. A much larger fraction of time with a stationary box (robot repositioning, circling) would point to a behavioural breakdown, such as distorted command directions or a lost contact.

```python
dt=0.02
def prog(k, D, src):
    n = int(D['length'][k])
    if src=='tr':
        bp = D['box_pose'][k,:n]; ce = D['corner_error'][k,:n].max(-1); tt = np.arange(n)*dt
    else:
        p = P[k]; bp = np.stack([p['box_pos[0]'],p['box_pos[1]'],p['box_yaw']],-1); ce = p['corner_max'].values; tt = p['t'].values - p['t'].values[0]
    # smooth box position over 0.5 s to reduce mocap jitter
    w=25
    ker=np.ones(w)/w
    bx = np.convolve(bp[:,0],ker,'same'); by=np.convolve(bp[:,1],ker,'same')
    sp = np.r_[0, np.hypot(np.diff(bx),np.diff(by))/np.diff(tt)]
    res = dict(k=k, T=round(tt[-1],1))
    for th in [0.5,0.3,0.15,0.08]:
        i = np.where(ce<th)[0]; res[f't<{th}'] = round(tt[i[0]],1) if len(i) else None
    res['frac_box_moving'] = (sp>0.02).mean().round(3)
    res['mean_speed_moving'] = sp[sp>0.02].mean().round(3) if (sp>0.02).any() else 0
    res['path_len_smooth']=np.nansum(np.hypot(np.diff(bx),np.diff(by))).round(2)
    res['frac_near'] = D['phases'][k,:n,0].mean().round(3)
    return res
print('TARGET'); print(pd.DataFrame([prog(k,tg,'tg') for k in range(16)]).to_string())
print('TRAIN'); print(pd.DataFrame([prog(k,tr,'tr') for k in range(16)]).to_string())
```