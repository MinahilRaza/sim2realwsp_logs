HYPOTHESIS: In the target environment robot0's gripper opens and closes about 0.53x as fast as in training, while both arms keep the training timing of their lift (robot1's own gripper is normal). Robot0 therefore loses synchrony and is still closing when the lift begins, so the grasp slips or is off-centre.

Run 68 shows that hover episodes cannot be recognised when the anticipated close begins. At F1g's new onset, both hover and normal episodes are still descending at about 3 mm/step, at overlapping heights (dz -0.031 vs -0.020). The hover is a pause that comes afterwards.

In the target the original policy succeeds in those hover episodes (seeds 1, 5, 6), because its late close still finishes before its late lift. F1g would make them close about 2 cm above the handle. The constant anticipation therefore trades about 21% of episodes at risk for the steep-ramp gains.

That makes F2 worth a second look. It is adaptive by construction: robot0's arm waits while its own fingers are moving, whatever their speed, and it does nothing in hover episodes, where the fingers are still. My objection was asymmetry, since robot1 keeps lifting. I will test whether that matters using natural variation in training: do episodes where robot0 grasps much later than robot1 still succeed?

I will also measure whether F2 keeps robot0's grip site from moving away from its handle while the fingers are closing in the target. I do this by projecting the predicted grip-site displacement onto the handle-to-grip direction, for training, target, and target with F2.

If late-robot0 asynchrony succeeds in training and F2 cuts the away-from-handle motion to training levels, F2 (alone or with a weak anticipation) becomes the better fix.

```python
ok=(g0_tr>=0)&(g1_tr>=0); asy=(g0_tr-g1_tr)
for lo,hi in [(-100,-10),(-10,-3),(-3,3),(3,10),(10,25),(25,500)]:
    m=ok&(asy>=lo)&(asy<hi); print(f'train grasp0-grasp1 in [{lo},{hi}): n={m.sum():3d} success {tr["success"][m].mean() if m.any() else np.nan:.2f}')
def away_drive(o, pa):
    a=np.clip(pa,-1,1); d=a[...,0:7]@A0[:7]*1000   # predicted grip-site displacement (mm/step)
    rel=-o[...,13:16]; n=np.linalg.norm(rel,axis=-1,keepdims=True)+1e-9; u=rel/n   # unit vector handle->grip site
    return (d*u).sum(-1), d
for nm,o,pa,m in [('train orig',obs_tr,base_tr['pa'],mv_tr),('target orig',obs_tg,base_tg['pa'],mv_tg),('target F2 1.9',obs_tg,pa_f2_tg,mv_tg),
                  ('target F2 1.5',obs_tg,pre_out({**W_orig,'W0':W_orig['W0']*np.r_[np.ones(67),1.5,1.5,np.ones(50)][None,:]},obs_tg),mv_tg)]:
    aw,d=away_drive(o,pa); print(f'{nm:14s} moving-finger states n={m.sum():4d}: away-from-handle drive mean {aw[m].mean():+.3f} mm/step, frac >0.5: {np.mean(aw[m]>0.5):.2f} | xyz {d[m].mean(0).round(2)}')
# also on all closing-window states (incl. settled)
for nm,o,pa,m in [('train orig',obs_tr,base_tr['pa'],cw_tr),('target orig',obs_tg,base_tg['pa'],cw_tg),('target F2 1.9',obs_tg,pa_f2_tg,cw_tg)]:
    aw,_=away_drive(o,pa); print(f'{nm:14s} closing window n={m.sum():4d}: away drive mean {aw[m].mean():+.3f}')
```