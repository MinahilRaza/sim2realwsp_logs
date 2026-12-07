HYPOTHESIS: The observations and the policy mapping are unchanged, since step-0 observations are identical and the recorded actions equal policy(obs), so a change in dynamics or actuation causes the failures; which one is still unknown.

The initial states match exactly and the actions are reproduced to 3e-8, so there is no observation offset and no altered action recording. Any difference must come from how actions become motion: actuator gain, friction, damping, delay, gravity or payload, gripper, or cube mass/friction. At step 0 the same action is applied to the same state in both environments, so the first transitions isolate the dynamics difference per joint. Next I will compare the first few steps (joint velocity, acceleration, position, gripper) for matched seeds, then look at how the failures look (height, distance, gripper opening). A delay would show no motion on step 1. A gain change would show a constant ratio across joints. Gravity or payload would show an action-independent offset. A gripper or cube change would show only after contact.

```python
idx = np.array([int(s) for s in tg['seed']])
OT, OG = tr['obs'][idx].astype(float), tg['obs'].astype(float)
AT, AG = tr['actions'][idx], tg['actions']
F = OBS_FIELDS
for t in range(0,6):
    print('--- t',t)
    print(' act tr', AT[:,t].mean(0)); print(' act tg', AG[:,t].mean(0))
    for f in ['joint_pos','joint_vel','joint_acc','gripper_qpos','gripper_qvel','eef_pos','cube_pos']:
        print('  ',f,'tr',OT[:,t,F[f]].mean(0),'tg',OG[:,t,F[f]].mean(0))
# per-episode ratio of joint_vel at t=1
r = OG[:,1,F['joint_vel']]/OT[:,1,F['joint_vel']]
print('vel ratio t=1 per ep\n', r)
print('a0\n', AT[:,0])
# outcome summary
print('ep seed succ ret | d(grip-cube) min, at end | cube z max, frac lifted | eef z end | qpos end')
for e in range(20):
    g=np.linalg.norm(OG[e,:,F['gripper_to_cube_pos']],axis=0) if False else np.linalg.norm(OG[e][:,F['gripper_to_cube_pos']],axis=1)
    cz=OG[e][:,2]; 
    print(idx[e], int(tg['success'][e]), round(float(tg['episode_return'][e]),1), 'train succ',int(tr['success'][idx[e]]), round(float(tr['episode_return'][idx[e]]),1),
      '| d min %.3f end %.3f'%(g.min(),g[-1]), '| cz max %.3f end %.3f fl %.2f'%(cz.max(),cz[-1],tg['is_success'][e].mean()), '| eef end',OG[e,-1,F['eef_pos']].round(3),'cube end',OG[e,-1,0:3].round(3),'| q',OG[e,-1,56:58].round(4), 'a7 end %.2f'%AG[e,-1,7])
```