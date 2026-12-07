HYPOTHESIS: the approach is speed-limited (joint 1 action saturated at 2.3, clipped to 1) and the closing threshold is slightly too early, so marginal high grasps occur; letting the hand go about 10 mm deeper before closing, equivalently making the policy see the cube slightly lower than it is (an input-reading shift), would move the closing grasp into the better-performing range.

The a7 closing is only weakly keyed to geometry, so a pure a7 patch would be a gated override. A reading shift on g2c z would instead move the whole approach set point, so first I need the physical limit: how low the hand can go (table contact) and what the grasp-depth distribution looks like. I'll check the minimum eef z over all episodes and the relation between the final hand-to-cube z offset (before lift) and outcomes, and verify that a deeper offset is not penalized (bad rate in the highest z_c10 bins).

```python
# min eef z over time (pre-lift, first 160 steps) in all eps
mn_tr = tr['obs'][:,:160,47].min(1); mn_tg = tg['obs'][:,:160,47].min(1)
print('min eef z (t<160): train quantiles', np.percentile(mn_tr,[0,5,25,50,75,100]).round(4), ' target', np.percentile(mn_tg,[0,25,50,100]).round(4))
# table height 0.80; cube rest z ~0.82; eef min vs cube half size
print('min eef z - 0.8 (mm): train mean %.1f'%((mn_tr.mean()-0.8)*1000))
# grasp depth at tl (first lift): g2c z at lift time vs bad
C2 = C.copy(); 
C2['gz_lift']=[ (tr['obs'][e,int(np.argmax(tr['is_success'][e])),9]*1000 if tr['is_success'][e].any() else np.nan) for e in range(100)]
C2['bin']=pd.cut(C2.gz_lift,[-40,-12,-6,-2,2,6,12])
print(C2.groupby('bin',observed=True)['bad'].agg(['mean','count']).round(2).T)
# hand-eef z at deepest point before lift vs bad
C2['minz']=mn_tr*1000-800
C2['bin2']=pd.qcut(C2.minz,5)
print(C2.groupby('bin2',observed=True)['bad'].agg(['mean','count']).round(2).T)
print('corr(bad, minz) %.2f ; corr(bad, z_c) %.2f ; corr(bad, x_c10) %.2f'%(np.corrcoef(C2.bad, C2.minz)[0,1], np.corrcoef(C2.bad, C2.z_c)[0,1], np.corrcoef(C2.bad, C2.x_c10)[0,1]))
# does the hand go lower (stronger descent) after the closing? eef z at tc, tc+10, tc+20 relative
print('mean eef z (mm above table) at tc, tc+5, tc+10, tc+20:', [round(float(np.mean([tr['obs'][e,int(C.tc[e])+k,47] for e in range(100)])*1000-800),1) for k in [0,5,10,20]])
```