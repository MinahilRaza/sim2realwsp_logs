HYPOTHESIS: the cube is about three times heavier in the target environment; marginal grasps that were good enough for the light cube (fingertip, edge or off-centre pinches, closing while still descending) now tilt, jam or drop the cube, and a properly held cube still sags because the hold actions are sized for the light load.

The last run showed how each failure unfolds. In episode 6 the target policy starts closing two steps earlier, pinches the top centimetre of the cube off-centre (cube 1.0 cm to one side and 1.1 cm below the grip site), then lifts only weakly (mean a1 about -0.2 instead of the saturated -1 seen in training) and hovers 1 cm above the table. In episode 16 one finger tips the heavy cube to 34 degrees, the other finger stays pinned at its open limit, and the policy waits with the gripper commanded closed for 400 steps. In episode 15 the fingers close on the cube's edge 2.4 cm off in x; in training this pinch still lifted the light cube, in the target it squirts out, tips over 90 degrees, and the policy then hovers 5 cm above it with the gripper shut and never reopens. So the heavy cube exposes weak grasps and unfamiliar cube poses. Before choosing what to edit I will check the three degraded-but-successful target episodes (0, 8, 18) and every drop event in both environments: how often a lifted cube falls out of the grip during the hold and what the grasp geometry was just before. If drops during the hold are much more frequent in the target and follow off-centre or pinch grasps, the repair must improve grip security and lift strength; if drops are equally frequent, the remaining effect is only the sag.

```python
def drop_events(O, IS, e):
    z = O[e, :, 2]
    lifted = z > 0.84
    ev = []
    for t in range(1, 500):
        if lifted[t-1] and not lifted[t]:
            ev.append(t)
    return ev

print('drop events (step where cube falls back below 0.84):')
nT = sum(len(drop_events(To, None, e)) for e in range(100))
nG = sum(len(drop_events(Go, None, e)) for e in range(20))
print(' train: total', nT, 'in 100 episodes; first 20 episodes:', sum(len(drop_events(To, None, e)) for e in range(20)))
print(' target: total', nG, 'in 20 episodes')
for e in range(20):
    dt, dg = drop_events(To, None, e), drop_events(Go, None, e)
    if dt or dg:
        print(f'  ep {e:2d} train drops at {dt} | target drops at {dg}')

def coarse(e):
    print(f'--- ep {e}: cube z / grip opening / g2c (x,y,z) / tilt; train then target')
    for s in list(range(90, 500, 20)) + [499]:
        a, b = To[e, s], Go[e, s]
        print(f' {s:4d} | {a[2]:.4f} {a[56]-a[57]:.4f} ({a[7]:+.3f} {a[8]:+.3f} {a[9]:+.3f}) tilt {tilt_deg(a[3:7]):5.1f} | {b[2]:.4f} {b[56]-b[57]:.4f} ({b[7]:+.3f} {b[8]:+.3f} {b[9]:+.3f}) tilt {tilt_deg(b[3:7]):5.1f}')

for e in [0, 8, 18]:
    coarse(e)
```