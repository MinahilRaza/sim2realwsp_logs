HYPOTHESIS: in the target the handle/latch is physically different (it moves further under the same finger push and slips out of the grasp after opening), so the grasp-and-turn phase is unreliable; the exact change (geometry, friction, stiffness) still needs to be pinned down

The handle moves at t≈21 in both environments (the finger tips touch the lever before the grip-site distance is small), but in the target it swings further for the same push (−0.106 vs −0.065; −0.188 vs −0.146), and late in the target episodes the fingers end fully closed (0.040) while in training they still hold the handle (0.028–0.033): the handle has escaped the grasp. Together with target ep 5, where the fingers stop at 0.019 and the arm stalls at 3.5 cm, this suggests a change in handle geometry/friction/compliance. I will inspect target ep 5 step by step (eef position relative to the handle, finger position, gripper and joint commands) to see whether the policy commands closing while the fingers are blocked, and where the gripper sits relative to the handle and door.

```python
e=5
o2,a2 = tg['obs'][e], tg['actions'][e]; o1,a1 = tr['obs'][e], tr['actions'][e]
print('target ep5: t | handle_to_eef (x,y,z) | door_to_eef | grip qpos | grip act | handle | mean|a[:7]|')
for t in range(30,150,6):
    print(f'{t:3d} | {np.round(o2[t,10:13],3)} | {np.round(o2[t,7:10],3)} | {o2[t,60]:.4f} | {a2[t,7]:+.2f} | {o2[t,13]:.3f} | {np.abs(a2[t,:7]).mean():.2f} {np.round(a2[t,:7],2)}')
print('train ep5:')
for t in range(30,150,6):
    print(f'{t:3d} | {np.round(o1[t,10:13],3)} | {np.round(o1[t,7:10],3)} | {o1[t,60]:.4f} | {a1[t,7]:+.2f} | {o1[t,13]:.3f} | {np.abs(a1[t,:7]).mean():.2f} {np.round(a1[t,:7],2)}')
```