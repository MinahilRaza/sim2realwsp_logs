HYPOTHESIS: the target door's handle assembly is physically different (gripper is not blocked by it on approach, and the fingers can close further on it), so the learned grasp geometry/alignment is off and the grip slips during turning/pulling.

The early-step dump shows a clear physical difference: in training ep0/ep17 the closed fingers get blocked at y≈-0.133 (11 cm in front of the handle site) and lift the handle negative (-0.06 to -0.15 rad) as the eef rises, whereas in the target the eef passes through the same region unimpeded and the handle does not move at all. Later, in the target, the fingers close much further (gap 0.010 → 0.001) while the policy believes it is holding the handle. Together this suggests the handle lever is geometrically different (e.g. shorter/thinner, or protruding less), or its collision/friction properties differ. I will now compare finger gap statistics while "holding" (handle_qpos in 0.3-1.4) and the eef-to-handle offset vector during turning, over all episodes in both environments, to characterise the shape difference and how the gripper sits on the handle.

```python
def phase_stats(o, a, label):
    hq=o[:,:,13]; g=o[:,:,60]; mask=(hq>0.3)&(hq<1.4)
    off=o[:,:,10:13]
    print(label, "N steps holding:", mask.sum(), "gripper_qpos0 percentiles [5,25,50,75,95]:", np.percentile(g[mask],[5,25,50,75,95]).round(4))
    print("   handle_to_eef mean (x,y,z):", off[mask].mean(0).round(4), "std", off[mask].std(0).round(4))
    # minimum gripper gap observed anywhere after step 50
    print("   min gripper gap after step 50 per episode (first 20):", g[:,50:].min(1)[:20].round(4))
phase_stats(o_tr,a_tr,'TRAIN'); phase_stats(o_tg,a_tg,'TARGET')
# handle offset vector relative to door body (xy) across train episodes -> yaw structure
v = o_tr[:,0,3:5]-o_tr[:,0,0:2]; ang=np.arctan2(v[:,1],v[:,0]); print("handle-door xy offset: norm", np.linalg.norm(v,axis=1).round(4)[:5], "angle range", ang.min().round(3), ang.max().round(3), "z offset", (o_tr[:,0,5]-o_tr[:,0,2])[:3])
```