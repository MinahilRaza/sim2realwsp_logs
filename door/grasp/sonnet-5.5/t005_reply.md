HYPOTHESIS: the gripper actuation or finger dynamics differ in the target (the gripper channel diverges first and fastest), which weakens the grip on the handle and door; that gives the later opening and the door/handle slipping back seen in ep 1.

The gripper channels (gripper_qpos at step 3: 1.8e-4) diverge before the joint positions (1.9e-6). That suggests the difference starts in the gripper. The a7 commands are also mild (0.2–0.8), not saturated. I'll compare early gripper_qpos, gripper_qvel and the a7 command in matched episodes, and the steady-state finger position when holding the handle.

```python
gq=OBS_FIELDS['gripper_qpos']; gv=OBS_FIELDS['gripper_qvel']
np.set_printoptions(linewidth=200, suppress=True)
for i in [0,2,4]:
    print("ep",i)
    print(" a7 tr", np.round(A_tr[i,:12,7],2)); print(" a7 tg", np.round(A_tg[i,:12,7],2))
    print(" gq0 tr", np.round(O_tr[i,:12,gq.start],5)); print(" gq0 tg", np.round(O_tg[i,:12,gq.start],5))
    print(" gq1 tr", np.round(O_tr[i,:12,gq.start+1],5)); print(" gq1 tg", np.round(O_tg[i,:12,gq.start+1],5))
# steady-state finger positions, late episode, successful ones
late = slice(300,500)
print("late gq tr (first20 succ)", np.round(O_tr[:20,late,gq].mean(axis=(1)),4)[[0,2,3,4,6,7,8]])
print("late gq tg", np.round(O_tg[:,late,gq].mean(axis=1),4)[[0,2,3,4,6,7,8]])
# overall mean gripper action in different phases
for name,A in [('tr',A_tr),('tg',A_tg)]:
    print(name,"mean a7 by 50-step block", np.round([A[:20 if name=='tr' else None, b:b+50,7].mean() for b in range(0,500,50)],2))
```