HYPOTHESIS: In the target environment the handle sits at a different place relative to the door leaf: door_pos is identical at t=0 but handle_pos differs by up to 1.6 cm. The policy's grasp approach is then miscalibrated, so it fails to reach and grip the handle, or reaches it late.

At t=0, door_pos, joints and eef are identical between matched episodes, but handle_pos (and so handle_to_eef) differs by up to 1.6 cm. Failing target episodes never get closer than about 3.8 cm to the handle and never turn it. Other episodes reach the handle late (t_reach of 193–233 instead of about 50). Next I'll measure the handle offset handle_pos − door_pos in the door's own rotated frame, for train and target, across all episodes. That tells me whether the shift is a constant offset (handle moved along some door axis), depends on the door rotation, or is a scaling. A constant offset in the door frame would confirm a moved handle. I'll also check whether the eef approach target (where the gripper settles before turning) moves along with the handle.

```python
def door_frame_offset(d, n):
    o = d['obs'][:n,0,:]
    off = o[:,3:6]-o[:,0:3]
    return off
off_tr = door_frame_offset(tr,100); off_tg = door_frame_offset(tg,20)
print('train handle-door offset (world) first 20:\n', np.c_[off_tr[:20], off_tg, off_tg-off_tr[:20]].round(4))
# estimate door rotation: angle of offset in xy plane
ang_tr = np.arctan2(off_tr[:,1], off_tr[:,0]); ang_tg = np.arctan2(off_tg[:,1], off_tg[:,0])
r_tr = np.linalg.norm(off_tr[:,:2],axis=1); r_tg = np.linalg.norm(off_tg[:,:2],axis=1)
print('xy radius tr', r_tr[:20].round(4)); print('xy radius tg', r_tg.round(4))
print('angle tr', ang_tr[:20].round(3)); print('angle tg', ang_tg.round(3)); print('angle diff', (ang_tg-ang_tr[:20]).round(3))
print('z offset tr', off_tr[:20,2].round(4), '\nz offset tg', off_tg[:,2].round(4))
```