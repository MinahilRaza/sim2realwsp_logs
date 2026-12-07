HYPOTHESIS: the cube is harder to lift in the target environment (most likely heavier, possibly combined with more slip in the fingers), so the arm sags under the load and the policy's lift/hold actions, sized for the training cube, leave it near or below the 0.84 m success height.

The last run supports a load effect: in the 16 episodes that succeed in both environments, the steady hold in the target needs clearly larger actions on the lifting joints (joint 1: -0.068 vs -0.033, joint 3: +0.040 vs +0.001, joint 5: +0.033 vs +0.012), and the held cube sits lower in 13 of 16 cases, with some only just above the threshold (0.8401, 0.8444, 0.8456). Episode 6 fails with the cube firmly grasped but hovering at about 0.83 m. The fingers also end wider in the target while holding (for example 0.045 vs 0.041 m), which could mean the cube is not squeezed into alignment as well. I will now examine the lift phase step by step in episode 6 and a both-success episode: gripper height, cube height, cube height relative to the gripper (slip), the arm actions on joints 1, 3, 5 and the joint velocities. If the target arm commands the same or larger upward actions but rises more slowly, the load is heavier; if the gripper rises normally but the cube falls behind it, the cause is slip.

```python
def lift_detail(e, steps):
    print(f'--- ep {e}  (train succ {int(tr["success"][e])}, target succ {int(tg["success"][e])})')
    print(' step | eef z tr/tg     | cube z tr/tg    | g2c z tr/tg       | a1 tr/tg     | a3 tr/tg     | a5 tr/tg     | a7 tr/tg    | grip tr/tg')
    for s in steps:
        a, b = To[e, s], Go[e, s]
        print(f' {s:4d} | {a[47]:.4f} {b[47]:.4f} | {a[2]:.4f} {b[2]:.4f} | {a[9]:+.4f} {b[9]:+.4f} | {Ta[e,s,1]:+.2f} {Ga[e,s,1]:+.2f} | {Ta[e,s,3]:+.2f} {Ga[e,s,3]:+.2f} | {Ta[e,s,5]:+.2f} {Ga[e,s,5]:+.2f} | {Ta[e,s,7]:+.2f} {Ga[e,s,7]:+.2f} | {a[56]-a[57]:.4f} {b[56]-b[57]:.4f}')

lift_detail(6, list(range(84, 130, 2)) + list(range(130, 200, 10)))
lift_detail(1, list(range(88, 130, 2)) + list(range(130, 200, 10)))
```