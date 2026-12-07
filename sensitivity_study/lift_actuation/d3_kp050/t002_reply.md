HYPOTHESIS: unknown

At step 0 the observations and actions are identical in all 20 matched pairs, so the initial sensors agree. The difference must therefore come from dynamics, actuation, contact, or a sensor effect that depends on time. Target returns are much lower even in the successes, so lifts happen late. Next I will look at the first steps of matched episodes, where actions are still close, and compare displacement and velocity response per unit action. A difference in free motion before contact would point to the actuator, gravity, inertia or a delay. A difference only after contact would point to friction, mass or the gripper.

```python
np.set_printoptions(linewidth=180, suppress=True, precision=4)
print(open('/data/edit_rules.json').read()[:1500])
O=OBS_FIELDS
for e in [0,1,4]:
    print('seed',seeds[e])
    for t in [1,2,3,5,8,12]:
        print(t,'qT',tg['obs'][e,t,O['joint_pos']],'\n  qTr',tr['obs'][m[e],t,O['joint_pos']])
        print('   vT',tg['obs'][e,t,O['joint_vel']],'\n  vTr',tr['obs'][m[e],t,O['joint_vel']])
        print('   aT',tg['actions'][e,t],'\n  aTr',tr['actions'][m[e],t])
# step-1 change
dT=tg['obs'][:,1]-tg['obs'][:,0]; dR=tr['obs'][m,1]-tr['obs'][m,0]
for k in ['cube_pos','joint_pos','joint_vel','joint_acc','eef_pos','gripper_qpos','gripper_qvel']:
    print(k,'T',dT[:,O[k]].mean(0),'R',dR[:,O[k]].mean(0))
```