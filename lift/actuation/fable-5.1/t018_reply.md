HYPOTHESIS: the policy's final-approach behaviour (deceleration, lateral alignment via joint 2, and gripper closing) is triggered by velocity cues calibrated to the training arm; in the ~0.72×-speed target arm these cues appear ~1–2 cm earlier in the descent, so the fingers close on the cube's upper edge.

Lateral alignment at a given height is identical in both environments, so geometry is not the problem; the premature a[2]=−1 and a[7]>0 are both partly explained by the joint-velocity inputs (swap: a[2] −0.85 → −0.40, a[7] 0.30 → −0.04). To see the exact sequence of events in the closed loop (what comes first: the slow velocities, the a[2] lateral command, the a[7] blip, the finger motion, or the arm stop), I print the full step-by-step time course of the final approach for matched episode 0 in both environments (all 8 actions, joint velocities, gripper state, g2c). That will show which policy output first deviates from the training pattern and in response to which input.

```python
def course(d,i,t0,t1):
    o=d['obs'][i]; a=d['actions'][i]
    print(' t   g2c(x,y,z)            a0..a6                                   a7    jv1 jv2 jv3 jv6       grip')
    for t in range(t0,t1):
        print('%3d'%t, o[t,7:10].round(3), a[t,:7].round(2), '%5.2f'%a[t,7], o[t,[32,33,34,37]].round(3), o[t,56].round(3))
print('TRAIN ep0'); course(tr,0,76,104)
print('TARGET ep0'); course(tg,0,96,132)
```