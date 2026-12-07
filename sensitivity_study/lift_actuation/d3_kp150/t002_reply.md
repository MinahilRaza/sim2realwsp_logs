HYPOTHESIS: The target environment changes the dynamics (arm, gripper or contact), not the sensors, because the step-0 observations are identical for all 20 matched seeds; which dynamics is still unknown.

The stored policy reproduces every recorded action, and observations at step 0 are exactly equal in the matched pairs. Training success is 0.91 and the matched training episodes return about 415, while the target ones return 100-400, so even successful target episodes are slow. Now I compare the first steps, where both environments receive the same action and the same state, to see which channel diverges first. I also check sensor self-consistency in the target (gripper_to_cube = cube - eef, cos/sin against joint_pos, velocity against position differences), since a sensor fault could start after step 0. Finally I summarise the phases per episode. If the one-step joint displacement per commanded action differs, the cause is in the arm actuation; if the arm matches but the fingers differ, it is the gripper.

```python
s=te['seed']; To=te['obs']; Ta=te['actions']; Ro=tr['obs'][s]; Ra=tr['actions'][s]
F=OBS_FIELDS
for t in range(1,6):
    print('t',t)
    for f in ['joint_pos','joint_vel','joint_acc','eef_pos','gripper_qpos','gripper_qvel','cube_pos']:
        print('  ',f,'train mean',Ro[:,t,F[f]].mean(0),' target mean',To[:,t,F[f]].mean(0),' maxabsdiff',np.abs(Ro[:,t,F[f]]-To[:,t,F[f]]).max())
print('act0',Ta[:,0].mean(0))
# consistency checks
def cons(o,n):
    g=o[...,F['gripper_to_cube_pos']]; c=o[...,F['cube_pos']]; e=o[...,F['eef_pos']]
    print(n,'g2c-(cube-eef)',np.abs(g-(c-e)).max(),np.abs(g-(e-c)).max(), 'cos',np.abs(np.cos(o[...,F['joint_pos']])-o[...,F['joint_pos_cos']]).max(),'sin',np.abs(np.sin(o[...,F['joint_pos']])-o[...,F['joint_pos_sin']]).max())
    dq=np.diff(o[...,F['joint_pos']],axis=1)*20; v=o[...,F['joint_vel']]; vm=(v[:,1:]+v[:,:-1])/2
    print('  vel consistency rms',np.sqrt(((dq-vm)**2).mean((0,1))),' vel rms',np.sqrt((v**2).mean((0,1))), 'slope',(dq*vm).sum((0,1))/(vm*vm).sum((0,1)))
    dg=np.diff(o[...,F['gripper_qpos']],axis=1)*20; gv=o[...,F['gripper_qvel']]; gm=(gv[:,1:]+gv[:,:-1])/2
    print('  grip vel consistency',np.sqrt(((dg-gm)**2).mean((0,1))),np.sqrt((gv**2).mean((0,1))))
cons(tr['obs'],'train'); cons(te['obs'],'target')
# phases
def phases(d,i):
    o=d['obs'][i]; g=np.linalg.norm(o[:,F['gripper_to_cube_pos']],axis=1)
    near=np.argmax(g<0.03) if (g<0.03).any() else -1
    grasp=np.argmax(d['rewards'][i]*2.25-(1-np.tanh(10*g))>0.2) 
    suc=d['is_success'][i]; first=np.argmax(suc) if suc.any() else -1
    return near,first,suc.sum(),np.abs(np.diff(suc.astype(int))).sum(),g.min(),o[:,F['cube_pos']][:,2].max(),o[-1,F['cube_pos']]
for k,sd in enumerate(s):
    print('seed',sd,'succ',int(te['success'][k]),'TARGET near,first,n,flips,gmin,zmax,final',phases(te,k),'| TRAIN',phases(tr,sd)[:6])
```