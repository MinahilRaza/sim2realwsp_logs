HYPOTHESIS: The target adds a 3-control-step (150 ms) action delay to all 8 channels, plus about 22% stronger arm actuation per unit of action (a stiffer joint controller). The loop then falls into a limit cycle near 1.3 Hz (joint-velocity power 193 versus 28 in training). The oscillation also flips the gripper command at the wrong moments, so the cube is dropped or never lifted.

Seed 1 shows the mechanism: during the approach the gripper opening goes 0.077, 0.038, 0.077, 0.042 (the gripper closes and reopens because its command is also delayed), the lateral error swings between -0.013 and +0.022, and after the first lift (z 0.86 at step 130) the cube is dropped. In training the same episode holds the cube steadily at 0.852. The dominant frequency in the target is 1.1 to 1.4 Hz, which a 3-step delay plus the arm lag can produce. Next I identify the closed loop properly. First I fit the gripper dynamics (does the opening speed depend on the sign of a7 only?). Then I check whether the policy's a7 is driven by fast inputs (joint velocity, acceleration, gripper velocity), by a counterfactual test that zeroes each input block. If some block drives the high-frequency flipping, it is the target for a causal edit.

```python
o=tr['obs'];a=tr['actions']
gap=o[:,:,56]-o[:,:,57]; dg=gap[:,1:]-gap[:,:-1]; a7=a[:,:-1,7]
free=(gap[:,:-1]>0.045)&(gap[:,:-1]<0.075)  # not touching, not at limit
for lo,hi in ((-1.01,-0.9),(-0.9,-0.5),(-0.5,-0.1),(-0.1,0.1),(0.1,0.5),(0.5,0.9),(0.9,1.01)):
    m=free&(a7>=lo)&(a7<hi); print('a7 in',(lo,hi),'n',m.sum(),'mean dgap',np.round(dg[m].mean(),5) if m.sum()>5 else None)
# target: gap response to a7[t-3]
gT=tg['obs'][:,:,56]-tg['obs'][:,:,57]; dT=gT[:,1:]-gT[:,:-1]; aT=tg['actions'][:,:,7]
for lo,hi in ((-1.01,-0.9),(0.9,1.01)):
    m=(gT[:,3:-1]>0.045)&(gT[:,3:-1]<0.075)&(aT[:,:-4]>=lo)&(aT[:,:-4]<hi); print('target a7[t-3] in',(lo,hi),'n',m.sum(),'mean dgap',np.round(dT[:,3:][m].mean(),5) if m.sum()>5 else None)
# chatter rate of a7 in hold phase
for nm,d,eps in (('train',tr,idx),('target',tg,range(20))):
    ac=d['actions'][eps][:,150:,7]; s=np.sign(ac); print(nm,'a7 sign flips per step (steps150+)',(s[:,1:]!=s[:,:-1]).mean().round(3), 'fraction |a7|>0.5',(np.abs(ac)>0.5).mean().round(3))
# counterfactual: zero input blocks (replace by training mean) at recorded target states -> change of action (esp. a7)
R=tg['obs'][:,100:400].reshape(-1,60); base=policy_act(P,R)
fields=list(F.keys()) if hasattr(F,'keys') else F
mu=np.array(NORM['obs_mean'])
for nm in ('joint_vel','joint_acc','gripper_qvel','joint_pos','gripper_qpos','cube_quat','gripper_to_cube_pos','eef_pos'):
    sl=F[nm]; X=R.copy(); X[:,sl]=mu[sl]; d=policy_act(P,X)-base
    print('clamp',nm,'mean |da| arm',np.round(np.abs(d[:,:7]).mean(),3),'a7',np.round(np.abs(d[:,7]).mean(),3),'sign flips of a7',np.round((np.sign(policy_act(P,X)[:,7])!=np.sign(base[:,7])).mean(),3))
```