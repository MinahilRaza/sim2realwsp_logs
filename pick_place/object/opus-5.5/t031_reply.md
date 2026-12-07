HYPOTHESIS: The target carton is about 3.7 cm shorter (centre 1.84 cm lower, top 3.7 cm lower), and the policy's descent and close commit are largely insensitive to hand height (open-loop or timed in z). It therefore commits at the same time and absolute height as in training, which is on or above the short carton's top.

This result contradicts part of my earlier model of the mechanism. At commit-aligned training states moved into the target world (hand 3.7 cm lower, carton 1.84 cm lower), the unedited network gives almost the same gripper command (e.g. +0.94 vs +0.94 at commit+1) and vertical command (−14.1 vs −16.1 mm) as on the original states. Locally, then, grip and descent do not depend on absolute height either. The edit leaves these commands training-like too, so its effect on the grasp depth would have to come from elsewhere. Next I'll measure directly how the policy's commanded vertical motion and grip depend on hand height. I'll sweep the hand vertically by exact IK (−8 to +8 cm, carton fixed) at states 20, 10 and 3 steps before commit across many training episodes. A flat response would mean the descent is timed or driven by other cues (time-like features such as joint velocity, gripper state, xy alignment), and the virtual-height edit cannot change the commit depth; the fix would then have to act on the descent or commit drive.

```python
def shift_hand(O, dz):
    return to_target_world(O, -dz, 0.0)  # hand up by dz, carton fixed
sel_eps=[e for e in range(100) if commit_idx(tr['actions'][e,:,7])>=30][:40]
for rel in [-20,-10,-3]:
    Os=np.array([tr['obs'][e, commit_idx(tr['actions'][e,:,7])+rel] for e in sel_eps])
    print('rel',rel, 'base dz above top med %.3f'%np.median(Os[:,51]-Os[:,9]-0.081))
    for dz in [-0.08,-0.04,-0.02,0,0.02,0.04,0.08]:
        O2=shift_hand(Os,dz); a2=policy_act(W_orig,O2); v=cmd_disp(O2,a2)
        print(f'   hand {dz:+.2f}: vz_cmd {1000*v[:,2].mean():+6.1f}  vxy {1000*np.linalg.norm(v[:,:2],axis=1).mean():5.1f}  grip {a2[:,7].mean():+.2f}')
```