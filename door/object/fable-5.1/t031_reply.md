HYPOTHESIS: a self-reinforcing loop drives the target failures: the lagging spring-loaded lever leaves the hand slightly ahead of the lever tip, which tips the policy's gripper sign process toward closing; the slowly closing fingers are read by the policy as "leave push mode", so it backs off at ~1.0 rad and the handle springs back.

Scaling down the finger-position input (with compensation at the open-finger reference) restores the elbow/wrist push in the target turn (a[3] 0.38 → 0.64-0.79, a[5] 0.21 → 0.35-0.46) with little change to the training turn, but it also raises the closing drive (p 0.59-0.66, fingers would shut completely) and alters the approach phase (a[3] −0.36 → +0.4 with fingers closed), so it is not yet acceptable as is. Before choosing between "ignore the fingers" and "keep the fingers open", I need to know whether fully open fingers are themselves a problem: training failure ep11 kept its fingers fully open (0.040/−0.040) and never got the handle past 1.2 rad, and ep9 had closed fingers and never turned it at all. I will inspect those two episodes (finger state, hand offset, handle angle, actions) to see what finger configuration is actually required to turn the lever.

```python
for e in [11,9]:
    print(f"TRAIN ep{e} (failure): t hq hinge dist eef-handle(xyz) f1 f2 a7 | a[0:7]")
    for t in list(range(30,200,10))+[250,300,400,499]:
        o=o_tr[e,t]; print(t, f"{o[13]:.2f} {o[6]:.2f} {np.linalg.norm(o[10:13]):.3f}", (-o[10:13]).round(3), f"{o[60]:.3f} {o[61]:+.3f} {a_tr[e,t,7]:+.2f} |", a_tr[e,t,:7].round(2))
```