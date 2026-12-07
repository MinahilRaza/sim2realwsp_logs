HYPOTHESIS: The target gripper's command slews about 3x more slowly, so closing takes about 14 steps instead of about 6. The policy starts the carry on a cue from the arm's own motion state (joint velocities/accelerations), which runs on arm time, unchanged in the target. So the carry starts after about 6 steps whether or not the slow fingers have reached the carton.

The input-group swap localises the trigger cleanly. Moving the joint velocity/acceleration inputs from the early-closing state (t0+3) into the premature-carry state (t0+8..12) turns the carry drive from −0.154 to +0.140 cm/step along the finger axis. Moving them the other way creates a carry (−0.185) in an early state. Swapping carton-relative pose, absolute positions, joint angles or orientations changes almost nothing, and the gripper inputs have only a small effect. So the policy's "time to move on" is read from arm dynamics: probably the descent settling, or a self-reinforcing response to motion that has already begun in the carry direction. Next I will split the trigger into velocities vs accelerations and into individual joints, and measure the effect at the onset itself (t0+4..7) as well as later. An onset carried mainly by accelerations (a deceleration "timer") would suggest a principled lever: the policy expects the gripper to finish within its arm-settling time, so anticipation (an earlier close) is the right fix. A trigger that is only positive feedback from velocity in the carry direction would make it a matter of what starts the motion.

```python
PA2=[];PB2=[]
for i in range(20):
    if tg['seed'][i] not in [0,9,10,14,18]: continue
    t0=first_close(tg,i); o=tg['obs'][i]
    for dt in [5,6,7]: PA2.append(o[t0+dt]); PB2.append(o[t0+2])
PA2=np.array(PA2); PB2=np.array(PB2)
print('onset states t0+5..7:',np.round(gframe_motion(W,PA2),3),' early t0+2:',np.round(gframe_motion(W,PB2),3))
for nm,(SAx,SBx) in [('late(t0+8..12)',(PA,PB)),('onset(t0+5..7)',(PA2,PB2))]:
    for g,cols in [('vel',list(range(35,42))),('acc',list(range(42,49)))]:
        X=SBx.copy(); X[:,cols]=SAx[:,cols]
        print(f" {nm}: swap {g} carry->early: {np.round(gframe_motion(W,X),3)}")
    for j in range(7):
        X=SBx.copy(); X[:,[35+j,42+j]]=SAx[:,[35+j,42+j]]
        print(f"   {nm}: joint {j} vel+acc carry->early: {np.round(gframe_motion(W,X),3)}")
# magnitude of joint velocities in early vs onset states
print('joint vel early (t0+2) mean',np.round(PB2[:,35:42].mean(0),3)); print('joint vel onset (t0+5..7) mean',np.round(PA2[:,35:42].mean(0),3))
print('joint acc early mean',np.round(PB2[:,42:49].mean(0),2)); print('joint acc onset mean',np.round(PA2[:,42:49].mean(0),2))
```