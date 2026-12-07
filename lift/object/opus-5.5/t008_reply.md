HYPOTHESIS: The target cubes are larger (half 2.4-2.5 cm), which raises the resting cube_z by ~3.5 mm. The policy appears to read the higher absolute cube height as "cube already lifted", so it commands closing early (dz ≈ −3.5 cm instead of ≈ −2 cm). The larger, rotated cube then collides with the open fingers, and in the hold phase the cube settles near the 0.84 threshold.

In ep 18 target the policy's gripper command jumped from −0.42 to −0.02 at step 74, while the observation was still pre-contact and identical to training except cube z (+3.8 mm) and gripper_to_cube z. In training, the same dz (≈ −0.034, at step 76) gave −0.40, so the jump is not explained by distance alone. The eef then stalls at z ≈ 0.856 from step 75 (vz → 0, cube pushed sideways) because the fingers hit the cube. Next I will verify that policy_forward reproduces the recorded actions. Then, with counterfactual forward passes on the pre-contact target steps of all 20 episodes, I will correct either cube_z only, gripper_to_cube z only, or both by the matched-episode offset, and compare the gripper and arm actions to the training actions. If correcting cube_z alone restores the training-like gripper command, the absolute cube-height reading is the culprit. If dz alone does it, the policy is merely reacting to the genuinely closer cube centre.

```python
W=current_weights()
def act(obs, W=W): return policy_act(W, obs)
# verify reproduction
A=act(tg['obs'][:, :, :].reshape(-1,60)).reshape(20,500,8)
print('max abs err target', np.abs(A-tg['actions']).max())
A2=act(tr['obs'][:20].reshape(-1,60)).reshape(20,500,8)
print('max abs err train', np.abs(A2-tr['actions'][:20]).max())
# offsets per episode
dh = (tg['obs'][:,0,2]-tr['obs'][:20,0,2])
# pre-contact steps: t from 40 to 72 where target and train eef agree within 1mm
res=[]
for e in range(20):
    ot=tg['obs'][e]; orr=tr['obs'][e]
    agree = np.abs(ot[:,45:48]-orr[:,45:48]).max(1)<0.0005
    T=np.arange(40,90); T=T[agree[T]]
    # only before first divergence
    if len(T)==0: continue
    T=T[:np.argmax(np.diff(np.r_[T,999])>1)+1]
    X0=ot[T].copy()
    Xc=X0.copy(); Xc[:,2]-=dh[e]           # cube_z corrected
    Xd=X0.copy(); Xd[:,9]+=dh[e]           # gripper_to_cube z corrected (cube - eef?) check sign below
    Xb=X0.copy(); Xb[:,2]-=dh[e]; Xb[:,9]+=dh[e]
    ref=tr['actions'][e][T]
    for nm,X in [('target',X0),('cz_corr',Xc),('dz_corr',Xd),('both',Xb)]:
        a=act(X); res.append(dict(ep=e,cond=nm,T0=T[0],T1=T[-1],grip_err=np.abs(a[:,7]-ref[:,7]).mean(),arm_err=np.abs(a[:,:7]-ref[:,:7]).mean(),grip_last=a[-1,7],ref_last=ref[-1,7]))
R=pd.DataFrame(res)
# check sign convention of gripper_to_cube
print('g2c vs cube-eef', np.abs(tr['obs'][0,:,7:10]-(tr['obs'][0,:,0:3]-tr['obs'][0,:,45:48])).max(), np.abs(tr['obs'][0,:,7:10]-(tr['obs'][0,:,45:48]-tr['obs'][0,:,0:3])).max())
print(R.groupby('cond')[['grip_err','arm_err']].mean())
print(R.pivot(index='ep',columns='cond',values='grip_last').join(R[R.cond=='target'].set_index('ep')[['T1','ref_last']]).round(3))
```