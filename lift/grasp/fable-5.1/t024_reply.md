HYPOTHESIS: cube loss and tumbling are frequent in the target because the stiff (non-impaling) contact makes grasps slip; a cube lying on a side face then drives the policy into a frozen state via the out-of-distribution quaternion x/y inputs, and separately a "wedged" one-finger grasp (one finger blocked fully open, cube tilted) leaves the policy dithering without lifting or releasing.

Zeroing the cube-quaternion x/y columns unfreezes every frozen state: the closed-finger deadlocks now produce a "rise and open/loosen" action (e.g. target ep15: joint-2/4 ≈ −0.8 with gripper −0.67; training ep57/65/89: joint-2/4 negative, gripper reduced from +1.0 to +0.25), the open-finger hover (ep84) produces a strong descend command, and normal-phase actions barely change (mean |Δa| 0.055 in approach, 0.008 in closing, 0.037 in hold, gripper sign flips ≈1–3%). The wedge states (target ep16/18) are not fixed by this edit, so I will now examine the wedge geometry in target ep16 (steps 84–104: finger positions, cube position/tilt relative to the eef, eef height) versus the training run where the same wedge resolved itself, to understand what the policy would need to do (open and re-centre, or lift anyway) and which input signals distinguish the wedge from a good grasp.

```python
def wedge_tl(R,i,t0,t1,step=2):
    O=R['obs'][i]; A=R['actions'][i]; rows=[]
    for t in range(t0,t1,step):
        o=O[t]; rows.append([t, *o[7:10].round(3), o[47].round(3), o[2].round(3), tilt_of(o[3:7]).round(0), *o[56:58].round(4), A[t,7].round(2), *A[t,[1,3]].round(2), grasp_bonus(R,i)[t].round(2)])
    return pd.DataFrame(rows,columns=['t','gc_x','gc_y','gc_z','eef_z','cube_z','tilt','g0','g1','a_grip','a_j2','a_j4','gb'])
def tilt_of(q):
    Rm = Rot.from_quat(q).as_matrix(); return np.degrees(np.arccos(np.clip(abs(Rm[2,2]),-1,1)))
def grasp_bonus(R, i):
    O = R['obs'][i]; r = R['rewards'][i]; d = np.linalg.norm(O[:,7:10], axis=1); return r*2.25 - (1-np.tanh(10*d))
print('ep16 TARGET'); print(wedge_tl(tg,16,80,112).to_string(index=False))
print('ep16 TRAIN'); print(wedge_tl(tr,16,80,150,3).to_string(index=False))
```