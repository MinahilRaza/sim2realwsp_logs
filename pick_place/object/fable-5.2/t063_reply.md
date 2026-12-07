HYPOTHESIS: The target carton is shorter in the vertical direction only (top about 3.7 cm lower in the world), and the policy's ballistic approach closes at a height timed for the tall carton, so on the short carton the fingers meet the top edge; this bites hardest for cartons far from the robot, where the hand arrives steeply tilted.

The tilt is set almost entirely by where the carton stands. Matched training and target episodes have the same tilt at contact (correlation 1.00), and in training tilt is a linear function of carton position (R² 0.96, rising with x and with distance in -y). Training success already falls with tilt: 96-97% below 30 degrees, 83% at 30-40, 68% at 40-50 and 0 of 3 above 50. In the target, 7 of the 9 episodes above 36 degrees failed, against 3 of 11 below. So the short carton removes the slack that far cartons had. My reading is that a tilted hand is also rolled, so one pad sits higher than the grip site; on the short carton that higher pad ends up at or above the top, and the lower pad then pushes the carton over. If that is right, the quantity that should separate outcomes is the height of the higher pad relative to the carton top, in both environments, and the gate would be more robust keyed on that than on the grip site alone. I will compute both pad heights at first contact and at grasp onset and test how well the higher-pad height separates successes from failures compared with the grip-site height.

```python
def pad_heights(o):
    R = Rot.from_quat(o[:,52:56]).as_matrix(); yz = R[:,2,1]; gap = o[:,60]-o[:,61]
    h = o[:,51]-o[:,9]
    return h, yz, h + 0.5*gap*np.abs(yz), h - 0.5*gap*np.abs(yz), R[:,2,0], R[:,2,2]
rows=[]
for name,d,top in (('train',tr,0.0749),('target',tg,0.0578)):
    for e in range(d['obs'].shape[0]):
        fm = first_move(d,e)
        if fm<40: continue
        o = d['obs'][e].astype(np.float64)
        h, yz, hu, hl, xz, zz = pad_heights(o[fm-1:fm])
        g = d['phases'][e][:,1]; t0 = int(np.argmax(g)) if g.any() else -1
        if t0>=0 and t0 < fm+25:
            hg, yzg, hug, hlg, _, _ = pad_heights(o[t0+1:t0+2]); hg, hug = hg[0], hug[0]
        else: hg, hug = np.nan, np.nan
        rows.append((name,int(d['seed'][e]),bool(d['success'][e]),h[0],yz[0],xz[0],top-hu[0],top-h[0],top-hug,top-hg))
P = pd.DataFrame(rows, columns=['env','seed','succ','h_fm','yax_z','xax_z','upper_below_top_fm','site_below_top_fm','upper_below_top_grasp','site_below_top_grasp'])
print(P[P.env=='target'].sort_values('upper_below_top_fm').round(3).to_string())
print('sign of yax_z over all first-contact states: min %.2f max %.2f (train), min %.2f max %.2f (target)'%(P[P.env=='train'].yax_z.min(), P[P.env=='train'].yax_z.max(), P[P.env=='target'].yax_z.min(), P[P.env=='target'].yax_z.max()))
Pt = P[P.env=='train']
for col in ('upper_below_top_fm','site_below_top_fm','upper_below_top_grasp','site_below_top_grasp'):
    b = pd.cut(Pt[col],[-0.05,0.0,0.005,0.01,0.015,0.02,0.03,0.1]); print('TRAIN success by', col); print(Pt.groupby(b,observed=True).succ.agg(['mean','count']).round(2).T.to_string())
```