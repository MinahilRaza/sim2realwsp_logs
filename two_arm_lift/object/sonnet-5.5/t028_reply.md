HYPOTHESIS: the target pot is larger (handles 2.8 cm higher, 1.4 cm farther out). The policy's descent is an almost input-independent default drive (shoulder joint 1 saturated, pre-clip +2.7) while the gripper is open. It ignores handle height, so the open gripper reaches the raised bar/rim early and misaligned, lands on it, and keeps pressing down, which blocks the lateral slide that would free it.

Occluding single fields barely moves the joint-1 drive (≤ 0.26 on a pre-clip value of +2.7), so the descent is essentially the network's default while the gripper is open. Yet in the target stall states the drive is much lower (median +1.1 / +1.0). Something in those states already makes the network back off. If I can identify it, the network's own mechanism for "ease off near/on the handle" could be strengthened or triggered earlier, instead of adding a hand-made bias. I'll swap observation fields one group at a time between stall states and comparable training approach states (steps 12-20, gripper open) and see which group moves joint 1 and cmd z from approach-like to stall-like values. Joint velocities (stalled arm) or finger asymmetry (contact) would point to a contact or velocity cue.

```python
# pair stalled target states with training approach states at steps 12-20 (random pairing, fixed seed)
rng=np.random.default_rng(0)
SA=O_tr[:,12:21].reshape(-1,119)
SS2=O_tg[fail_e][:,40:150:5].reshape(-1,119)
pairA=SA[rng.integers(0,len(SA),len(SS2))]
groups={'g2h':['gripper0_to_handle0','gripper1_to_handle1'],'pot/handles':['pot_pos','pot_quat','handle0_xpos','handle1_xpos'],
        'jpos':['robot0_joint_pos','robot0_joint_pos_cos','robot0_joint_pos_sin','robot1_joint_pos','robot1_joint_pos_cos','robot1_joint_pos_sin'],
        'jvel':['robot0_joint_vel','robot1_joint_vel'],'jacc':['robot0_joint_acc','robot1_joint_acc'],
        'eef':['robot0_eef_pos','robot0_eef_quat','robot0_eef_quat_site','robot1_eef_pos','robot1_eef_quat','robot1_eef_quat_site'],
        'grip':['robot0_gripper_qpos','robot0_gripper_qvel','robot1_gripper_qpos','robot1_gripper_qvel']}
bS=preclip(Wt,SS2); bA=preclip(Wt,pairA)
print('stall j1 pre-clip r0,r1:',np.median(bS[:,1]).round(2),np.median(bS[:,9]).round(2),' approach:',np.median(bA[:,1]).round(2),np.median(bA[:,9]).round(2))
for gname,fl in groups.items():
    m=SS2.copy()
    for f in fl: m[:,OBS_FIELDS[f]]=pairA[:,OBS_FIELDS[f]]
    o=preclip(Wt,m)
    print(f'stall with {gname} from approach: j1 r0 {np.median(o[:,1]):+.2f}  r1 {np.median(o[:,9]):+.2f}')
```