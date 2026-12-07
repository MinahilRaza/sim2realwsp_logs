HYPOTHESIS: The target cube is larger and much heavier, so while holding, the weight acts as an extra constant load (≈ action offset [0, −0.09, 0, +0.05, 0, +0.05, 0]). The policy's height-holding feedback only counters it by sagging ~1 cm, which leaves the cube near or below the 0.84 m success threshold. Grip slip (−0.65 vs −0.44 mm/100 steps) and grip-command wavering (≤ 1-2 negative steps in a row in both environments) are minor; approach collisions with the bigger cube are a secondary cause.

The gripper controller is confirmed to be sign-based: finger trajectories are identical for a7 = −1 and −0.33, and the fingers move one step after a7 turns positive. Grip wavering is the same in both environments and slip is only slightly larger, so a gripper edit has weak justification. The hold-height sag is the main threat to success: most target final cube heights are within ~1 cm of 0.84. To choose between an input-reading fix and a feedforward/gain fix, I need to know which inputs set the policy's hold height. Next, on recorded hold states, I will compute how the lift drive (joint action projected on the eef-z Jacobian) responds to ±1 cm perturbations of cube_z alone, eef_z alone, and gripper_to_cube z alone, plus a consistent "whole-arm-lower" perturbation built from pairs of hold states. If the lift drive depends mostly on absolute cube_z/eef_z, the hold height is a set point in those inputs, and an anticipatory term gated on "holding" is the natural way to supply the extra torque.

```python
def L_of(X): return lift(act(X)).mean()
base=L_of(Og); baset=L_of(Ot)
print('base lift target %.4f train %.4f'%(base,baset))
def pert(O,fields_deltas):
    X=O.copy()
    for idx,dv in fields_deltas: X[:,idx]+=dv
    return X
tests={'cube_z +1cm':[(2,0.01)],'eef_z +1cm':[(47,0.01)],'g2c_z +1cm':[(9,0.01)],
       'cube_z&eef_z +1cm (g2c same)':[(2,0.01),(47,0.01)],
       'gripper_qpos close 3.5mm':[(56,-0.0035),(57,0.0035)],
       'joint_vel x0':None}
for nm,fd in tests.items():
    for O,lab in [(Ot,'train'),(Og,'target')]:
        if fd is None:
            X=O.copy(); X[:,31:38]=0; X[:,38:45]=0
        else: X=pert(O,fd)
        print(f'{nm:30s} {lab:6s} dLift={L_of(X)-L_of(O):+.4f}')
# joint-level contributions: real height change involves joints; estimate using q1 perturbation consistent (q, cos, sin)
def joint_pert(O,j,dq):
    X=O.copy(); q=X[:,10+j]+dq; X[:,10+j]=q; X[:,17+j]=np.cos(q); X[:,24+j]=np.sin(q); return X
for j in range(7):
    print('joint',j,'+0.02rad dLift train %+.4f target %+.4f'%(L_of(joint_pert(Ot,j,0.02))-baset, L_of(joint_pert(Og,j,0.02))-base))
```