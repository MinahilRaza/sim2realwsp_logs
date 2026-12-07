HYPOTHESIS: unknown — the early "divergences" are float-level noise (1e-6 to 1e-5), so the real physical difference must appear later, probably when the gripper interacts with the cube.

The last run showed that the first differences between matched episodes are tiny rounding-level differences in gripper velocity and joint acceleration, not a physical event; the trajectories are effectively identical through the reach phase. That rules out changed arm gains, action scaling or observation offsets during free motion, because those would produce visible differences from step 1. So the difference most likely lies in the contact phase: gripper closing, finger-cube friction, cube mass, or the gripper actuator. I will now print phase-level time series for the three target failures (6, 15, 16) and some degraded ones (0, 8, 18) next to their training twins: cube height, gripper opening, gripper command, distance to cube and reward. If the cube rises with the gripper and then drops out while the fingers stay closed around nothing, that points to slipping (friction or mass); if the fingers stop at a different opening for the same command, it points to the gripper actuator.

```python
def summarize(e, steps):
    print(f'--- episode {e}: train success {int(tr["success"][e])} return {tr["episode_return"][e]:.1f} | target success {int(tg["success"][e])} return {tg["episode_return"][e]:.1f}')
    print(' step | cube z tr/tg  | grip open tr/tg (q0-q1) | a7 tr/tg     | dist tr/tg     | rew tr/tg')
    for s in steps:
        otr, otg = To[e, s], Go[e, s]
        print(f' {s:4d} | {otr[2]:.4f} {otg[2]:.4f} | {otr[56]-otr[57]:.4f} {otg[56]-otg[57]:.4f}         | {Ta[e,s,7]:+.2f} {Ga[e,s,7]:+.2f}  | {np.linalg.norm(otr[7:10]):.4f} {np.linalg.norm(otg[7:10]):.4f} | {Tr[e,s]:.3f} {Gr[e,s]:.3f}')

steps = list(range(0, 130, 6)) + list(range(130, 500, 30)) + [499]
for e in [6, 15, 16]:
    summarize(e, steps)
```