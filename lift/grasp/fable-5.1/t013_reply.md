HYPOTHESIS: in the target the cube no longer gets impaled by the fingers (contact is stiff — heavier cube, harder contact or weaker gripper), so diagonal/off-centre grasps are unstable: when the fingers squeeze, the cube rotates and pops out (ep0 t=149, ep8 t=119 with a_grip=+1), whereas in training the fingers sink deep into the light/soft cube and the grasp is nearly unbreakable.

The losses in the target happen while the gripper command is +1: the fingers suddenly accelerate from the cube surface to fully closed and the cube drops, i.e. the cube is squeezed out, not released. Both lost episodes (0, 8) have relative yaw ≈ 55–60° (near-diagonal grasp), the most unstable configuration when the pads press on edges. I will now track the cube yaw relative to the gripper and the cube tilt during the hold in both environments for several episodes: in training I expect the yaw to drift toward face-alignment (explaining the shrinking separation) or stay fixed with deep penetration; in the target I expect the yaw to drift just before the pop-out. This tells me whether the fix must avoid diagonal/off-centre grasps (approach phase) or stabilise the hold (grip command).

```python
def tilt_of(q):
    Rm = Rot.from_quat(q).as_matrix(); return np.degrees(np.arccos(np.clip(abs(Rm[2,2]),-1,1)))
for i in [0,8,2,3]:
    for name,R in [('tr',tr),('tg',tg)]:
        O=R['obs'][i]
        ts=[95,100,105,110,120,130,140,145,148,149,150,152,160,200,300,499]
        yaw=[np.degrees((yaw_of(O[t,3:7])-yaw_of(O[t,48:52]))%(np.pi/2)).round(1) for t in ts]
        tl=[tilt_of(O[t,3:7]).round(1) for t in ts]
        sep=[(O[t,56]-O[t,57]).round(3) for t in ts]
        print(f'ep{i} {name} relyaw', yaw); print(f'       tilt  ', tl); print(f'       sep   ', sep)
```