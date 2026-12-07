HYPOTHESIS: the target cube is heavier or less well gripped, so during the lift it slips in the grasp more than in training; failures happen when the slip happens before the cube clears the 0.84 m threshold.

The xy-displacement and yaw numbers are confounded by failed lifts, so they say little. A cleaner probe is slip during the lift: the change of the cube-minus-gripper vertical offset (g2c z) between just after grasp and the plateau, matched across environments. I'll compute it for all episodes where both runs lifted, and also summarize in the 100 training episodes how slip relates to success.

```python
def slip_stats(d, E):
    rows=[]
    for e in range(E):
        s = d['is_success'][e]
        if not s.any(): rows.append((e,np.nan,np.nan,np.nan)); continue
        tl = int(np.argmax(s))
        o = d['obs'][e]
        gz = o[:,9]   # cube z - eef z (gripper_to_cube z is cube - eef)
        # g2c z just before lift (tl-3), at tl, and tl+30, tl+100
        rows.append((e, gz[min(tl+30,499)]-gz[max(tl-5,0)], gz[min(tl+100,499)]-gz[max(tl-5,0)], tl))
    return np.array(rows)
st_tr = slip_stats(tr,100); st_tg = slip_stats(tg,20)
print('ep slip30 tr/tg  slip100 tr/tg  tl tr/tg')
for e in range(20):
    print(e, st_tr[e,1].round(4), st_tg[e,1].round(4), '|', st_tr[e,2].round(4), st_tg[e,2].round(4), '|', st_tr[e,3], st_tg[e,3])
ok = ~np.isnan(st_tr[:20,1]) & ~np.isnan(st_tg[:,1])
print('mean slip30 tr/tg matched', np.nanmean(st_tr[:20][ok,1]).round(4), np.nanmean(st_tg[ok,1]).round(4), ' slip100', np.nanmean(st_tr[:20][ok,2]).round(4), np.nanmean(st_tg[ok,2]).round(4))
print('all train mean slip30', np.nanmean(st_tr[:,1]).round(4), 'std', np.nanstd(st_tr[:,1]).round(4))
# summary of final-phase success vs episode properties in train (cube size from cube z at rest)
size = tr['obs'][:,0,2]-0.8
print('train: cube half-size for success vs fail', size[tr['success']].mean().round(4), size[~tr['success']].mean().round(4))
print('target: cube half size', (tg['obs'][:,0,2]-0.8).round(4)); print(tg['success'].astype(int))
```