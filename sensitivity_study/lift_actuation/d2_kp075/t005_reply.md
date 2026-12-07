HYPOTHESIS: The target delays all actions by exactly 2 control steps and uses a softer arm controller (kp ≈ 37.5 vs 50), so the policy's fast feedback (velocity/acceleration inputs and the gripper command) oscillates and the arm lags, causing missed grasps and drops.

In training the holding gripper command chatters with a ~2-step period. In the target it oscillates with a ~6-8 step period and goes open for 2-4 steps at a time, and several failures first lift at step ~120 and drop later. Other failures (seeds 2, 24, 25) lose the cube while closing or lifting and retry indefinitely. I now check which inputs drive the fast action components. I ablate the groups (joint_vel, joint_acc, gripper_qvel, cube/gripper offsets) on recorded hold and approach states and measure the change in every action. I also check the gripper's response to its command (does only the sign matter?) and whether the arm model residuals grow while holding. If residuals stay small, payload and friction are not involved.

```python
W=current_weights(); G={k:F[k] for k in ['cube_pos','cube_quat','gripper_to_cube_pos','joint_pos','joint_pos_cos','joint_pos_sin','joint_vel','joint_acc','eef_pos','eef_quat','eef_quat_site','gripper_qpos','gripper_qvel']}
def raw(Ob): # pre-clip action
    return policy_forward(W,Ob)[5]
# phase masks on train matched + all train
hold_tr=(tr['obs'][:,:,2]>0.84); 
X=tr['obs'][hold_tr][::40]; m=tr['obs'].reshape(-1,60)
print('hold states',X.shape,' obs std of norm vel/acc',)
base=raw(X)
print('std of raw actions over hold states',base.std(0))
print('group ablation (replace by mean over the hold states): rms raw action change')
for k,s in G.items():
    Y=X.copy(); Y[:,s]=X[:,s].mean(0); print('%20s'%k,np.sqrt(((raw(Y)-base)**2).mean(0)))
# approach states
ap=np.zeros(tr['obs'].shape[:2],bool); ap[:,20:80]=True
X2=tr['obs'][ap][::10]; b2=raw(X2); print('approach')
for k,s in G.items():
    Y=X2.copy(); Y[:,s]=X2[:,s].mean(0); print('%20s'%k,np.sqrt(((raw(Y)-b2)**2).mean(0)))
# gripper response to command sign: target change of width per step as function of delayed command, in free air (fw>0.06)
for nm,Ob,Ac,d in [('tr',O,A,0),('ta',P,B,2)]:
    f=fw(Ob); df=f[:,1:]-f[:,:-1]
    a=np.zeros_like(Ac[:,:,7]); a[:,d:]=Ac[:,:500-d,7] if d else Ac[:,:,7]
    # close runs starting from open: response vs magnitude of command
    rows=[]
    for e in range(20):
        for t in range(d+3,60,1):
            pass
    print(nm,'open cmd: mean df',df[(a[:,:-1]<0)].mean(),' close:',df[(a[:,:-1]>0)].mean())
    idx=[(e,t) for e in range(20) for t in range(d+2,480) if f[e,t]>0.077 and a[e,t]>0 and (a[e,t-2:t]<0).all()]
    mags=np.array([a[e,t] for e,t in idx]); d1=np.array([f[e,t+1]-f[e,t] for e,t in idx])
    for lo,hi in [(0,.1),(.1,.3),(.3,.6),(.6,1.01)]:
        q=(mags>=lo)&(mags<hi); print('  first close step, cmd in',lo,hi,'n',q.sum(),'df',d1[q].mean() if q.any() else None)
```