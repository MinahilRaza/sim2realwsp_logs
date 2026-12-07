HYPOTHESIS: the target lever's restoring torque makes the handle lag and the hand ride lower/forward; the policy's near-balanced gripper sign process then tips toward closing, the fingers slowly close, the rear finger loses its hook on the lever, the hand slides off and the handle springs back.

The hinge angle is the policy's main "close the gripper" cue (+0.19 a7 per 0.1 rad), handle angle a weak one, and the z offset acts the other way, so the extra closing in the target is not a clean "hand too low" misread; it is a small tilt of a 50/50 sign process that the incremental gripper integrates. A −0.2 shift of the a7 output turns the turn-phase fraction of close-steps to 0.38/0.44 (train/target, i.e. fingers drift to the open limit) while leaving the approach closing (0.59) and the pull grasp (0.83/0.70) in place. Before adopting it I want to check, within the target set, whether finger closure actually predicts failure: for each target episode I will record the finger opening and hand offset when the handle crosses 0.6 rad, the fraction of close-steps in the turn, and the eventual peak angle. If episodes with more-open fingers at that point reached higher peaks (ep1/ep19 included), keeping the fingers open is a justified lever; if not, the push/offset pathway must be addressed too.

```python
rows=[]
for e in range(20):
    hq=o_tg[e,:,13]; t6=int(np.argmax(hq>0.6)) if (hq>0.6).any() else -1
    m=turn_mask(o_tg)[e]; p=(a_tg[e,m,7]>0).mean()
    rows.append([e, yaw[e].round(3), t6, o_tg[e,t6,60].round(3), o_tg[e,t6,61].round(3), (-o_tg[e,t6,10:13]).round(3), p.round(3), hq.max().round(2), tg['success'][e]])
print(pd.DataFrame(rows,columns=['ep','yaw','t_hq>0.6','f1','f2','eef-handle@0.6','p_close_turn','peak','succ']).to_string(index=False))
# same for training: finger gap at hq=0.6 and peak
rows=[]
for e in range(100):
    hq=o_tr[e,:,13]; t6=int(np.argmax(hq>0.6)) if (hq>0.6).any() else -1
    rows.append([o_tr[e,t6,60], o_tr[e,t6,61], hq.max(), tr['success'][e]])
r=np.array(rows); print("TRAIN f1@0.6 percentiles", np.percentile(r[r[:,2]>0.6,0],[5,25,50,75,95]).round(3), "f2", np.percentile(r[r[:,2]>0.6,1],[5,25,50,75,95]).round(3), "n reaching 0.6:", (r[:,2]>0.6).sum())
```