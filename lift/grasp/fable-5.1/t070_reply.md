HYPOTHESIS: The target's rigid contacts break the sloppy learned grasps (pop-outs, wedges, deadlocks, slow slip); for side-lying cubes the policy has no approach behaviour at all (lateral command toward the cube ≈0 even with open fingers), so those states can at best be partially unfrozen.

Velocity feedback is weak (an imposed 2 mm/step rise raises the upward command only from +0.24 to +0.36 mm/step) and the rise stalls within 1–2 cm with the gripper still commanded closed in the training deadlocks, so the slow rise produced by the edits cannot snowball into the learned recovery; only target ep15 opens, and even open-fingered states next to a side-lying cube (tr84) show no lateral approach. Before closing this thread I check one last thing: whether the missing approach to a side-lying cube is caused by the residual tilt input (half gain still leaves 3–4σ) or by the quaternion z/w scaling, by evaluating tr84/tr86/tg15 states with an upright quaternion and with the tilt gain at 0.5/0.2/0, measuring the lateral command toward the cube, descent and gripper. If upright quaternions restore an approach, the side-lying case is a tilt-input problem (worth weighing against hold robustness); if not, the policy simply never learned to grasp a side-lying cube and I will accept the partial fix and move to final consolidation.

```python
for nm,o in [("tr84 open fingers",otr[84,150:500]),("tr86 half-closed",otr[86,150:500]),("tg15 (after opening?)",otg[15,300:500])]:
    print("==",nm,"fingers",np.round(o[0,56:58],3),"g2c cm",np.round(o[0,7:10]*100,1),"quat",np.round(o[0,3:7],2))
    print("  ",report("current W, as is",o)); print("  ",report("current W, upright quat",upright(o)))
    for s in [0.2,0.0]:
        print("  ",report("s=%.1f, as is"%s,o,tilt_scaled(s)))
    print("  ",report("ORIG, upright quat",upright(o),Worig))
# compare with a normal approach state at similar relative position: do we see toward-cube commands there?
# pick train states t in 60..80 where g2c_z ~ -4.5cm and lateral offset 2-4cm
sel=[]
for e in range(100):
    o=otr[e,55:85]; m_=(np.abs(o[:,9]+0.045)<0.01)&(np.linalg.norm(o[:,7:9],axis=1)>0.015)&(np.linalg.norm(o[:,7:9],axis=1)<0.045)
    sel.append(o[m_])
S=np.concatenate(sel); print("normal approach states n=%d:"%len(S)); print("  ",report("current W",S))
```