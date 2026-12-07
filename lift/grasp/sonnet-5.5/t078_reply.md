HYPOTHESIS: in the target's "high or tilted grasp but not lifting" failures (eps 6 and 16), the policy is not trying to lift. At t = 150 in ep 6 its arm action has cosine −0.55 to the typical lift action, with joint 2 pushing down, and it stays that way even if I set gz to the lift-time value. So the cause is not gz. Something else in the state keeps it in a "push down" mode, and the cube-pose inputs (cube y +2.4σ, cube z −1.3σ because the cube is still on the table) are the main outliers.

To identify the responsible input group causally, I'll swap one group at a time in the ep 6 hold state (t = 150) with the mean pre-lift state of successful train episodes. For each swap I'll measure the arm-action cosine to the typical lift and a7. The same swap on ep 16 (t = 150) serves as a second case.

```python
donor = np.mean([o.mean(0) for o in lift_obs], axis=0)   # mean pre-lift obs of clean successful train episodes
gl = {'cube_pos':[0,1,2],'cube_pos_z':[2],'cube_pos_xy':[0,1],'cube_quat':[3,4,5,6],'g2c':[7,8,9],'joint_pos':list(range(10,17))+list(range(17,31)),
      'joint_vel':list(range(31,38)),'joint_acc':list(range(38,45)),'eef_pos':[45,46,47],'eef_quat':list(range(48,56)),'gripper_qpos':[56,57],'gripper_qvel':[58,59]}
def test_swap(O, e, t, label):
    base_o = O[e,t].copy(); a=act_x(normalize(base_o)[None])[0][0]
    print(f'--- {label}: baseline a7 {a[7]:+.2f}, cos-to-lift {cosf(a[:7],mean_lift):+.2f}, |arm| {np.linalg.norm(a[:7]):.2f}')
    for g,idx in gl.items():
        o2=base_o.copy(); o2[idx]=donor[idx]; a2=act_x(normalize(o2)[None])[0][0]
        print(f'   swap {g:13s} -> a7 {a2[7]:+.2f}, cos {cosf(a2[:7],mean_lift):+.2f}, |arm| {np.linalg.norm(a2[:7]):.2f}')
test_swap(TG_O,6,150,'target ep6 t=150')
test_swap(TG_O,16,150,'target ep16 t=150')
# is cube z (lift progress) read by the policy? vary cube z in ep6 state only
o=TG_O[6,150].copy()
for cz in [0.82,0.83,0.84,0.86,0.88]:
    o2=o.copy(); o2[2]=cz; a2=act_x(normalize(o2)[None])[0][0]
    print(f'ep6 with cube z={cz}: cos-to-lift {cosf(a2[:7],mean_lift):+.2f} a7 {a2[7]:+.2f}')
```