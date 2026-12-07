HYPOTHESIS: the +1 cm world-x bias (and 3 mm noise) on the observed handle position makes the gripper arrive ~1 cm off along the lever at the critical moment when it opens its fingers around the lever, so the lever hits a finger instead of passing between them (asymmetric finger positions, one finger pushed to −0.026) and the arm stays jammed in front of the handle.

In training ep 7 the eef reaches (0.036, 0.115, −0.038) relative to the door at t=40 with fingers opening to ±0.02 while the handle starts to turn; in the target the eef stalls at (0.053, 0.141, −0.036) with fingers at (0.0002, −0.015)→(0.0095, −0.026), i.e. one finger is blocked by the lever, and the policy keeps commanding the same stuck action for 400 steps. The decisive divergence happens between t≈25 and 45. I will print that window at single-step resolution for ep 7 (train vs target) with the finger axis in world coordinates derived from eef_quat_site, and then quantify with forward passes how much of the action difference at these steps is caused by the +1 cm bias versus the noise (feed the target obs with bias removed / with noise smoothed and compare actions).

```python
def quat_to_R(q):  # robosuite quats are (x,y,z,w)
    x,y,z,w = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
R = quat_to_R(o_tr[7,30,F['eef_quat_site']]); print("R (columns = gripper axes in world) at train ep7 t=30:\n", R)
R2 = quat_to_R(o_tr[7,30,F['eef_quat']]); print("R from eef_quat:\n", R2)
for e,o,a,lab_ in [(7,o_tr,tr['actions'],'TRAIN'),(7,o_tg,tg['actions'],'TARGET')]:
    print(lab_, "ep", e)
    ed = eef_rel_door(o[e]); hd = o[e][:,F['handle_pos']]-o[e][:,F['door_pos']]; hq=f(o[e],'handle_qpos')[:,0]; gq=f(o[e],'gripper_qpos')
    for t in range(24,48,2):
        print(f"t={t} eef-door {ed[t]} hdl-door {hd[t]} h2e {o[e][t,F['handle_to_eef_pos']]} hq {hq[t]:.3f} grip {gq[t]} a7 {a[e,t,7]:5.2f} a {a[e,t,:7]}")
```