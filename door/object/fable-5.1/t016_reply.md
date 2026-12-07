HYPOTHESIS: the target handle's restoring spring makes the handle lag, which shifts the policy's gripper command a[7] slightly toward "close"; the fingers (an integrating position target) then slowly close, and because the policy uses the finger opening as its phase cue for "at the handle, push down", the elbow/wrist drive collapses (a[3] 0.99 → 0.32 when fingers close), the hand slides off and the handle springs back.

The counterfactual swaps show that gripper_qpos alone accounts for most of the lost drive: restoring the training finger opening raises a[3] by +0.63, a[2] by +0.25 and a[5] by +0.30, with handle_to_eef_pos second (+0.28 on a[3]). So the fingers' slow closure in the target (0.031 → 0.003 while a7 only averages +0.05) is the proximate cause of the weak push. I now need to confirm (i) that the fingers integrate sign(a7) (incremental gripper target) — then a small positive bias in the sign of a7 closes them over ~150 steps; and (ii) what drives a7 positive in the target (swap attribution for a[7]). If confirmed, the fix should target the a[7] pathway (keep the fingers open while turning) and/or the policy's dependence of its push on gripper_qpos.

```python
# (i) gripper dynamics: dq vs sign(a7)
for label,o,a in [('TRAIN',o_tr,a_tr),('TARGET',o_tg,a_tg)]:
    g=o[:,:,60]; dg=g[:,1:]-g[:,:-1]; s=np.sign(a[:,:-1,7])
    print(label, "mean dq | a7>0:", dg[s>0].mean().round(5), " a7<0:", dg[s<0].mean().round(5), "corr(dg, a7):", np.corrcoef(dg.ravel(), a[:,:-1,7].ravel())[0,1].round(3), "corr(dg, sign a7):", np.corrcoef(dg.ravel(), s.ravel())[0,1].round(3))
    # mean sign of a7 in turning phase steps 40-150
    print("   mean sign(a7) steps 40-150:", s[:,40:150].mean().round(3), " frac a7>0:", (a[:,40:150,7]>0).mean().round(3))
# dependence of finger step on |a7|: bin by a7 magnitude
a7=a_tr[:,:-1,7].ravel(); dg=(o_tr[:,1:,60]-o_tr[:,:-1,60]).ravel(); gq=o_tr[:,:-1,60].ravel(); m=(gq>0.01)&(gq<0.03)
for lo,hi in [(-1,-0.7),(-0.7,-0.3),(-0.3,0),(0,0.3),(0.3,0.7),(0.7,1.01)]:
    mm=m&(a7>=lo)&(a7<hi); print(f"a7 in [{lo},{hi}): mean dq {dg[mm].mean():+.5f} n={mm.sum()}")
# (ii) attribution for a7 in target ep2 turn
base,res=swap_attrib(2, list(range(50,150,5)), 7)
print("a[7]: target mean", base[:,0].mean().round(3), "train-matched mean", base[:,1].mean().round(3))
order=np.argsort(-np.abs(res.mean(0))); print([(fields[j], round(res.mean(0)[j],3)) for j in order[:8]])
```