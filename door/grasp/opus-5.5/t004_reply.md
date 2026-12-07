HYPOTHESIS: The change is in dynamics, and the first channel to diverge in every matched episode is the gripper (gripper_qpos and gripper_qvel at steps 2–8, before any joint or door channel), so the gripper, i.e. finger actuation or strength, is the prime suspect.

Free-space arm tracking is unchanged: the joint displacement per unit action is the same within 0.01 for all 7 joints. The divergences are tiny and start in the gripper channels in all three episodes I checked. The handle and door channels follow later, as consequences. Next I'll compare gripper behaviour directly in matched episodes: the gripper command a[7], finger positions, how fast the fingers close for a given command, and the steady-state finger opening when closed with and without the handle in the grasp. A changed finger travel, speed or force would confirm the hypothesis. Identical gripper response would send me back to the door/handle mechanism.

```python
gq = OBS_FIELDS['gripper_qpos']; gv = OBS_FIELDS['gripper_qvel']
for i in [0,2,5]:
    print('ep',i)
    for t in [0,1,2,3,4,5,8,12,20,40,60,80,100,150,200,300,499]:
        print(f'  t{t:3d} a7 tr {A[i,t,7]:+.2f} tg {At[i,t,7]:+.2f} | gq tr {O[i,t,gq].round(4)} tg {Ot[i,t,gq].round(4)} | gv tr {O[i,t,gv].round(3)} tg {Ot[i,t,gv].round(3)}')
```