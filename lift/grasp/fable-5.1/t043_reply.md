HYPOTHESIS: The target's rigid cube contacts punish the sloppy grasp geometry the policy learned under soft contacts (closing with ~1 cm lateral offset and arbitrary yaw); the eef yaw is nearly constant across episodes (std 0.7°) and joint 7 barely moves (range 0.12 rad), so wrist alignment is not available to the network without large out-of-distribution inputs.

The counterfactual wrist rotation shows that even ±20° on joint 7 (16 normalised σ) wrecks the policy: arm actions change by ~0.8 on average and the gripper command flips in 87–100% of cases, so a yaw-alignment term on a[6] is not feasible without blinding the network to q7/eef-quat inputs it relies on; I drop that route. Since the eef yaw is essentially fixed, the failure variable is cube yaw mod 90° in the world plus lateral offset at closing (successful diagonal grasps in the target had offsets ≤4 mm, failed ones >6 mm; training successes close with a median offset of 11.5 mm). I now want to see exactly how the pop-outs unfold in ep0/ep8 (timing of lift after closing, cube rotation during squeeze, finger separation, arm actions) to decide between "close only when better centred" and "wait for the grasp to settle before lifting" as the mechanism to target. If the cube rotates/slides for many steps after closing and the lift starts during that transient, delaying the lift is the lever; if the cube is already displaced at the moment of closing, centring is.

```python
np.set_printoptions(precision=3, suppress=True, linewidth=160)
for e in [0,8]:
    o=otg[e]; a=atg[e]; th=np.degrees(yaw(o[:,3:7]))
    print("=== target ep",e)
    print(" t   cube_x  cube_y  cube_z  yaw   g2c_x  g2c_y  g2c_z  eef_z   g0     g1    a7   |a_arm|")
    for t in list(range(86,130,2))+list(range(130,200,5)):
        print("%3d  %.4f %.4f %.4f %6.1f %6.1f %6.1f %6.1f %.4f %.4f %.4f %+.2f %.2f"%(t,o[t,0],o[t,1],o[t,2],th[t],o[t,7]*1000,o[t,8]*1000,o[t,9]*1000,o[t,47],o[t,56],o[t,57],a[t,7],np.abs(a[t,:7]).mean()))
# compare training matched ep0 around closing
e=0; o=otr[e]; a=atr[e]; th=np.degrees(yaw(o[:,3:7]))
print("=== train ep0")
for t in range(86,130,3):
    print("%3d  %.4f %.4f %.4f %6.1f %6.1f %6.1f %6.1f %.4f %.4f %.4f %+.2f %.2f"%(t,o[t,0],o[t,1],o[t,2],th[t],o[t,7]*1000,o[t,8]*1000,o[t,9]*1000,o[t,47],o[t,56],o[t,57],a[t,7],np.abs(a[t,:7]).mean()))
```