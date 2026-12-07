HYPOTHESIS: the target cube is ~20% larger; besides occasional finger/top collisions, the policy's steady-state lift height is set by its inputs (likely the wider finger opening, gripper_qpos ≈0.07 vs 0.045-0.06 in training, which partly resembles the "open/approaching" state), so in the target it hovers with the cube only marginally above 0.84 m and sometimes lets it sag below the success height.

Target ep 10 is not a collision: the grasp is clean (fingers close to 7.0 cm, the diagonal extent of the 4.9 cm cube at a 39° relative yaw), but the lift is slow and stops with the eef at 0.850 m and the cube centre at ~0.8445 m at best, then sags to 0.839 m — just below the threshold at the end — whereas its training twin lifts the cube to 0.855 m and hovers there with the eef at 0.862 m. The policy was trained only to exceed 0.84 m, so its hover height is a learned set point with small margin that depends on its inputs; the clear input differences while holding are the finger spacing (gripper_qpos) and the cube's relative height. I will now quantify the hover height statistics (mean cube z, eef z, finger opening during the last 100 steps) for all training and target episodes and check, within the training set, whether episodes with wider finger openings (diagonal grasps) hover lower; a clear negative correlation between finger opening and hover height in training would support the gripper_qpos pathway, and the target episodes would be expected to continue that trend.

```python
def hover_stats(o, succ, hs_all, idxs):
    rows=[]
    for i in idxs:
        seg = o[i,-100:,:]
        held = (seg[:,2] > 0.835).mean()
        rows.append(dict(ep=i, succ=bool(succ[i]), hs=round(hs_all[i],4), cubez=round(seg[:,2].mean(),4), cubez_min=round(seg[:,2].min(),4),
                         eefz=round(seg[:,47].mean(),4), qsum=round((seg[:,56]-seg[:,57]).mean(),4), dz=round(seg[:,9].mean(),4), held=round(held,2)))
    return pd.DataFrame(rows)
htr = hover_stats(otr, tr['success'], hs_tr, range(100)); htg = hover_stats(otg, tg['success'], hs_tg, range(20))
print(htg.to_string())
hs_ok = htr[htr.succ]
print('train succ hover: cubez mean %.4f min %.4f | eefz mean %.4f | qsum mean %.4f' % (hs_ok.cubez.mean(), hs_ok.cubez.min(), hs_ok.eefz.mean(), hs_ok.qsum.mean()))
print('corr(qsum, eefz) train succ:', np.corrcoef(hs_ok.qsum, hs_ok.eefz)[0,1].round(3), ' corr(qsum,cubez):', np.corrcoef(hs_ok.qsum, hs_ok.cubez)[0,1].round(3))
print('corr(hs, cubez):', np.corrcoef(hs_ok.hs, hs_ok.cubez)[0,1].round(3))
# binned
hs_ok2 = hs_ok.copy(); hs_ok2['qbin'] = pd.cut(hs_ok2.qsum,[0.03,0.045,0.05,0.055,0.06,0.07])
print(hs_ok2.groupby('qbin')[['cubez','eefz','dz']].agg(['mean','count']))
tg_ok = htg[htg.cubez>0.835]
print('target (held) hover: cubez mean %.4f eefz %.4f qsum %.4f' % (tg_ok.cubez.mean(), tg_ok.eefz.mean(), tg_ok.qsum.mean()))
```