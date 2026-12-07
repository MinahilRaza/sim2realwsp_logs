HYPOTHESIS: the target changes the physical properties of the door assembly or gripper contact (handle or hinge friction/damping/spring, or finger behaviour). That makes the grip on the handle looser and the door open more slowly. It is unclear whether this alone explains the failures.

Late in the episode the fingers hold a different configuration: training (0.027, −0.009), target (0.040, −0.0004). So in the target one finger is at its open limit and the other at the centre line, a different grasp. The a7 command is also lower late (0.30 against 0.42), probably because the policy reads the finger state. Before explaining the grasp I need to separate the pre-contact differences (handle and hinge settling in the first steps) from the contact-phase differences, and to check whether the target and training failures are really the same kind (stalling about 3 cm from the handle).

```python
np.set_printoptions(linewidth=220, suppress=False, precision=6)
for i in [0,5,7]:
    print("ep",i)
    print(" handle tr", O_tr[i,:8,hq]); print(" handle tg", O_tg[i,:8,hq])
    print(" hinge  tr", O_tr[i,:8,hg]); print(" hinge  tg", O_tg[i,:8,hg])
    print(" handle_pos tr", O_tr[i,:6,3:6][:,0], " tg", O_tg[i,:6,3:6][:,0])
# Looking at stalls: failure episodes: distance trajectory and handle
def traj(O,i,ts):
    d=np.linalg.norm(O[i,:,10:13],axis=1)
    return np.round(d[ts],3)
ts=np.arange(0,500,25)
print("tr9 dist",traj(O_tr,9,ts)); print("tr11 dist",traj(O_tr,11,ts))
print("tg5 dist",traj(O_tg,5,ts)); print("tg14 dist",traj(O_tg,14,ts))
print("tr5 dist",traj(O_tr,5,ts)); print("tg1 dist",traj(O_tg,1,ts))
# all-100 train: distance at t=100..150 mean for fail vs success
d_tr=np.linalg.norm(O_tr[:,:,10:13],axis=2)
print("train failing eps", np.where(tr['success']==0)[0])
print("train min dist per fail", d_tr[tr['success']==0].min(axis=1))
```