HYPOTHESIS: The target gripper has a much lower finger force limit (about a quarter of nominal, finger speed capped at 0.050 m/s); the policy approaches with the gripper closed and opens it while already touching the handle, and the weak finger cannot push open against the handle, so in some episodes the handle never gets between the fingers and the policy stays stuck.

The gripper-frame analysis identified the finger axis: in the eef_quat frame the local y component of the handle offset correlates 0.91 with the clamp centre (f0+f1)/2 during training holds and has the same mean (0.0096 vs 0.0087 m), so local y is the coordinate along which the fingers slide, with finger 0 on the positive side. This lets me read off directly whether the handle is between the fingers (f1 < y < f0) or outside them. I will now trace the handle's gripper-frame coordinates alongside both finger positions through the approach for the stuck target episodes (5, 14), the sagging one (1) and their training twins, plus a summary over all episodes of where the handle is relative to finger 0 when the fingers start opening. If the stuck episodes show the handle at y above finger 0 (outside) while successful ones have it inside, the failure is a blocked opening and the remedy is earlier opening.

```python
HLt = h_local(To, slice(52,56)); HLg = h_local(Go, slice(52,56))
def trace2(O, HL, C, e, ts):
    for t in ts:
        print(f't={t:3d} d {np.linalg.norm(O[e,t,10:13]):.3f} loc[x {HL[e,t,0]:+.3f} y {HL[e,t,1]:+.3f} z {HL[e,t,2]:+.3f}] f0 {O[e,t,60]:.4f} f1 {O[e,t,61]:+.4f} cmd {C[e,t]:+.1f} handle {O[e,t,13]:+.3f} hinge {O[e,t,6]:+.3f}')
ts = [24,28,32,34,36,38,40,42,44,46,48,50,54,58,62,70,80,100,130,160,200,300,499]
for e in [14,1]:
    print(f'===== TRAIN ep {e}'); trace2(To,HLt,c_tr,e,ts)
    print(f'===== TARGET ep {e}'); trace2(Go,HLg,c_tg,e,ts)
```