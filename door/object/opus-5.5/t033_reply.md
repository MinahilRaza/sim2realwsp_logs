HYPOTHESIS: The gripper–handle contact in the target holds less (lower friction, or possibly a slightly smaller lever cross-section). Pressing the turning lever down pushes the hand radially out along the lever. In training friction plus the policy's inward push hold it; in the target the hand slides past the lever tip (radial 13.5–15 cm vs 12.7 cm). Then the fingers close, and the network reads the closed fingers as "not holding" and stops pushing inward.

Widening the fingers in the network's input restores the inward radial push on target turning states (−5.6 → −28.6) but not the downward press (−0.4 → −1.6, vs −16.8 in training). The same counterfactual strongly changes pre-contact actions (joints 3–5 change by 0.34–0.77). So a global gripper_qpos-input edit or an always-on gripper-open bias would disturb the approach. I also need to settle "less friction" versus "thinner lever", since a rigid lever between the pads should block closing fingers regardless of friction. I'll look at the exact first-contact step t*: whether the target handle and hinge show any contact response at all, compared with training. I'll also compare finger widths at first grasp across all 20 pairs. Contact response at t* with a smaller dragged rotation points to friction; no contact response in the target, plus systematically narrower grasp widths, points to geometry.

```python
rows=[]
for e in range(20):
    t=first[e]
    rows.append(dict(e=e,t=t,
        tr_dhq=(O_tr[e,t+2,13]-O_tr[e,t-1,13]).round(4), tg_dhq=(O_tg[e,t+2,13]-O_tg[e,t-1,13]).round(4),
        tr_dhg=(O_tr[e,t+2,6]-O_tr[e,t-1,6]).round(4), tg_dhg=(O_tg[e,t+2,6]-O_tg[e,t-1,6]).round(4),
        tr_ddoor_mm=(np.linalg.norm(O_tr[e,t+2,0:3]-O_tr[e,t-1,0:3])*1000).round(3), tg_ddoor_mm=(np.linalg.norm(O_tg[e,t+2,0:3]-O_tg[e,t-1,0:3])*1000).round(3),
        tr_maxfing=O_tr[e,t:t+40,60].max().round(4), tg_maxfing=O_tg[e,t:t+40,60].max().round(4)))
df=pd.DataFrame(rows); print(df.to_string())
print('mean maxfing tr %.4f tg %.4f'%(df.tr_maxfing.mean(),df.tg_maxfing.mean()))
```