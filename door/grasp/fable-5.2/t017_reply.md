HYPOTHESIS: The target gripper has a much lower finger force limit (finger speed capped at 0.050 m/s); the policy opens the gripper late and hesitantly as it sweeps in beside the handle, and when finger 0 meets the handle before it is fully open the weak actuator cannot push it open, so the handle never enters the gripper; a looser hold during the pull is a secondary effect.

The swap experiment shows that the switch from close to open is triggered by geometry: transplanting the later handle-to-eef offset alone moves a[7] by -0.19 to -0.28, and all position-type inputs together by -0.36 to -0.69, while the finger velocity inputs push back by up to +0.33 once the fingers are moving, which is the hesitation. Before choosing an edit I need to understand the approach geometry, because opening earlier is only safe if the open finger does not hit the handle during the sideways sweep. I will trace, in the gripper frame, the handle's depth and lateral position against both finger positions for the early-contact failures (target episode 5 and training failures 49 and 78) and for a clean success, between t=24 and t=70. This should show whether the handle is blocked on the outer side of finger 0, on its tip, or on its inner side, and how much lateral room exists for opening earlier.

```python
def trace3(O, HL, C, A, e, ts):
    for t in ts:
        print(f't={t:3d} d {np.linalg.norm(O[e,t,10:13]):.3f} loc[x {HL[e,t,0]:+.3f} y {HL[e,t,1]:+.3f} z {HL[e,t,2]:+.3f}] f0 {O[e,t,60]:.4f} f1 {O[e,t,61]:+.4f} cmd {C[e,t]:+.1f} a7 {A[e,t,7]:+.2f} handle {O[e,t,13]:+.3f}')
ts = [20,24,26,28,30,32,34,36,38,40,42,44,46,48,50,54,58,62,70,90,150,300]
print('===== TRAIN ep 5 (success)'); trace3(To,HLt,c_tr,Ta,5,ts)
print('===== TARGET ep 5 (fail)'); trace3(Go,HLg,c_tg,Ga,5,ts)
print('===== TRAIN ep 78 (fail)'); trace3(To,HLt,c_tr,Ta,78,ts)
print('===== TRAIN ep 49 (fail)'); trace3(To,HLt,c_tr,Ta,49,ts)
```