HYPOTHESIS: Lower gripper–handle friction in the target lets the lever slide in the hand. As the fingers close over the slipping lever, the policy reads the smaller gripper_qpos as a cue to stop pressing toward the pivot (radial push flips from −15 to +2 mm/step) and to pull less. That feedback loop finishes the slip, and the handle stalls before the latch releases.

The input-swap test points to gripper_qpos as the single strongest pathway. Putting the training finger opening into target states fully restores the inward radial push (+2.4 → −16.3 vs −14.8 in training) and 35% of the outward pull. Hand-pose inputs (eef_quat, handle_to_eef) close part of the tangential/axial gaps, and joint_vel/acc and door features matter little. Before choosing between "read the gripper differently" and "grip harder", I need the hand's geometry relative to the lever. I'll convert eef_quat (robosuite x,y,z,w) to the gripper's axes: finger-closing direction = local y, approach direction = local z. I'll express them in the lever frame during turning in both environments. If the fingers close across the lever's tangential direction (above/below), pressing uses normal forces and the outward pull relies on friction. That would explain why lower friction specifically breaks the axial hold and fingers closing means the lever is sliding out.

```python
from scipy.spatial.transform import Rotation as Rot
for name,O in [('tr',O_tr),('tg',O_tg)]:
    for e in [2,7]:
        u,tt,n=lever_vecs(O,e)
        for t in [60,90,120]:
            Rm=Rot.from_quat(O[e,t,52:56]).as_matrix(); Rs=Rot.from_quat(O[e,t,56:60]).as_matrix()
            proj=lambda v: np.array([v@u[t],v@tt[t],v@n[t]]).round(2)
            print(name,e,t,'hq %.2f'%O[e,t,13],'eef_quat: x',proj(Rm[:,0]),'y',proj(Rm[:,1]),'z',proj(Rm[:,2]),'| site: y',proj(Rs[:,1]),'z',proj(Rs[:,2]))
```