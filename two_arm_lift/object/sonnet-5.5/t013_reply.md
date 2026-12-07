HYPOTHESIS: the target pot is larger (handles 2.8 cm higher, 1.4 cm farther out). During the approach the policy descends at a nearly fixed, phase-driven rate (cmd z ≈ -15 to -20 mm/step regardless of g2h z), so the outer finger lands on top of the raised bar before the gripper is laterally aligned. It then keeps pushing down and outward and stays stuck. Pot mass or size may also affect the lift.

The response curves show weak vertical feedback. At training approach states, shifting g2h z by ±6 cm changes cmd z by only about 1 mm. At stalled target states the sensitivity is larger but still never reverses the sign: cmd z goes from -17 to -10 mm robot0 and -13 to -3 mm robot1. The gripper command opens or closes moderately with g2h z. In training the descent runs at about -20 mm until the fingers surround the bar (g2h z ≈ +0.01), then the gripper closes and the lift command (+30-50 mm) begins.

Before designing a fix I need the full picture of later-phase failures. Seed 11 reaches success at step 135 but fails at the end, and seed 5 lifts very late. A heavier or bigger pot may change lifting and holding. I'll compare pot bottom height (pot z - half height: 0.084 target, 0.07 train) over time, the hold height, grasp counts, and the pot tilt for target successes against training.

```python
def quat_tilt(qxyzw):
    x,y,z,w=qxyzw[...,0],qxyzw[...,1],qxyzw[...,2],qxyzw[...,3]
    # z-axis of body in world: third column of rotation matrix
    zz = 1-2*(x*x+y*y)
    return np.degrees(np.arccos(np.clip(zz,-1,1)))
for e,s in enumerate(seeds_tg):
    i=idx[int(s)]
    bt = O_tg[e,:,2]-0.084; bb=O_tr[i,:,2]-0.07
    tl = quat_tilt(O_tg[e,:,3:7]); tlt=quat_tilt(O_tr[i,:,3:7])
    print(int(s), int(tg['success'][e]), 'TG bottom@[150,300,499]', bt[[150,300,499]].round(3), 'max',bt.max().round(3),'tilt end',tl[-1].round(1),
          '| TR bottom', bb[[150,300,499]].round(3),'tilt end',tlt[-1].round(1), '| TG eefz end', O_tg[e,-1,[56,106]].round(3),'TR', O_tr[i,-1,[56,106]].round(3))
print('train final bottom height successes: median', np.median((O_tr[:,-1,2]-0.07)[tr['success']]).round(3))
```