HYPOTHESIS: the target cube is ~20% larger (half side 2.4-2.5 cm); the policy descends with a learned ~1.4 cm lateral offset along the finger axis which the fully-open 8 cm gripper tolerates for a 4.0-4.4 cm cube but not for a 4.8-5.0 cm (rotated) cube, so a finger lands on the cube's top, the descent stalls and the policy closes the gripper prematurely on the cube edge.

The detailed trace shows the divergence at t=77-78: the target eef descent slows (3 mm/2 steps instead of 4.7 mm), the cube is pressed down by 0.3 mm (contact), and at the same step the policy switches into its grasp pattern (a7 goes from −0.19 to +0.44, large joint commands) while 3.3 cm above the cube centre instead of the usual ~1-2 cm; in training the identical approach descends to 1 cm above the centre before closing. So the policy is reacting to a collision between a finger and the top of the bigger cube, which happens because the approach has a persistent lateral error of ~1.4 cm along the finger (y) direction. To confirm this across episodes, I will compute for all 20 target and 100 training episodes the grasp onset (first a7>0 after descending), the eef height above the cube top, the lateral offset projected onto the gripper finger axis (from eef_quat), the cube's relative yaw, and the half-extent of the cube along the finger axis plus the offset versus the 4 cm half-opening; the expectation is that target failures (and the training failures) have offset + half-extent > ~4 cm while successes stay below.

```python
def finger_axis(q):  # eef quat x,y,z,w -> gripper y axis in world
    return R.from_quat(q).apply(np.array([0,1,0.]))
def grasp_onset(a, o, i):
    # first step where a7>0.3 after step 20
    idx = np.where(a[i,20:,7] > 0.3)[0]
    return 20+idx[0] if len(idx) else None
def summarize(o, a, succ, hs_all, idxs):
    rows=[]
    for i in idxs:
        t = grasp_onset(a,o,i)
        if t is None: rows.append((i,None)); continue
        fa = finger_axis(o[i,t,48:52])
        g = o[i,t,7:10]
        off_f = abs(np.dot(g[:2], fa[:2]/np.linalg.norm(fa[:2])))   # offset along finger axis
        off_p = np.hypot(g[0],g[1])
        gyaw = np.arctan2(fa[1],fa[0])
        cy = yaw(o[i,t,3:7])
        rel = (cy-gyaw) % (np.pi/2); rel = min(rel, np.pi/2-rel)
        hs = hs_all[i]
        ext = hs*(np.cos(rel)+np.sin(rel))
        rows.append(dict(ep=i, t=t, succ=bool(succ[i]), hs=round(hs,4), eef_above_top=round(o[i,t,47]-(o[i,t,2]+hs),4),
                         off_f=round(off_f,4), lat=round(off_p,4), rel_deg=round(np.degrees(rel),1), ext=round(ext,4), need=round(ext+off_f,4)))
    return pd.DataFrame(rows)
hs_tr = otr[:,5:15,2].mean(1)-0.80; hs_tg = otg[:,5:15,2].mean(1)-0.80
print('finger axis at t=0:', finger_axis(otr[0,0,48:52]).round(3), ' site quat axis:', finger_axis(otr[0,0,52:56]).round(3))
dtg = summarize(otg, atg, tg['success'], hs_tg, range(20)); print(dtg.to_string())
dtr = summarize(otr, atr, tr['success'], hs_tr, range(100))
print(dtr[~dtr.succ].to_string())
print('train succ: need mean %.4f max %.4f ; off_f mean %.4f' % (dtr[dtr.succ].need.mean(), dtr[dtr.succ].need.max(), dtr[dtr.succ].off_f.mean()))
```