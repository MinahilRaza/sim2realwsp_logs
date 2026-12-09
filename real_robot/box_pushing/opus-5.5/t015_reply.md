HYPOTHESIS: The target robot's body stays level (pose commands are zero, pitch ≈ 0). In training the robot stands nose-up by about 5° (projected_gravity x ≈ -0.09). This shift in a constant-like input may move the network's internal state. Together with the ±0.15 velocity cap and the extra delay, it could change the push behaviour.

The target pose path is entirely zero (pose_target, pose_smoothed and sdk_sent_pose all 0; pitch 0.002-0.005 rad, base height 0.52 m). Training has projected_gravity x ≈ -0.09, so either the simulated walking controller holds a nose-up stance or the arm-control network commands one in training. The arm-control network's outputs are otherwise similar in both environments. Next I will check whether the training pitch offset is present from the first step (a standing-posture offset) or arises only while pushing, and how it varies within and between rollouts. Then I will run counterfactual forward passes. On target observations I will replace projected_gravity with training-typical values; on training observations I will set it level. If a 0.09 change in gravity x moves the actions substantially, the pitch offset is a causal input pathway. If actions barely change, the pitch is a physical side effect but not a network-level cause.

```python
pg_tr = tr['obs'][:,:,6:9]
print('train grav x at step 0..5 (first 10 rollouts)', pg_tr[:10,0,0].round(3), pg_tr[:10,5,0].round(3))
print('train grav x by phase: mean over steps 0-50', np.nanmean(pg_tr[:,:50,0]).round(3), ' 50-500', np.nanmean(pg_tr[:,50:500,0]).round(3), ' all', np.nanmean(pg_tr[...,0]).round(3))
print('train grav y', np.nanmean(pg_tr[:,:50,1]).round(3), np.nanmean(pg_tr[...,1]).round(3))
print('per-rollout mean grav x (train, first 20)', np.nanmean(pg_tr[:20,:,0],1).round(3))
print('target grav x per rollout', np.array([np.nanmean(tg['obs'][k,:int(tg['length'][k]),6]) for k in range(16)]).round(3))
# counterfactual: actions on target obs with grav replaced
W = current_weights()
def act(obs): return policy_forward(W, obs)[-1]
X = Otg[::5].copy()
base = act(X)
for gx in [-0.03,-0.06,-0.09,-0.12]:
    Xm = X.copy(); Xm[:,6]=gx; Xm[:,7]=-0.03; Xm[:,8]=-np.sqrt(1-gx**2-0.03**2)
    a = act(Xm)
    d = np.clip(a,-1,1)-np.clip(base,-1,1)
    print('target obs, grav x=',gx,' mean |d clipped action|', np.abs(d).mean(0).round(3), ' mean d', d.mean(0).round(3))
Xt = Otr[::5].copy(); bt = act(Xt)
Xm = Xt.copy(); Xm[:,6]=0.0; Xm[:,7]=0.0; Xm[:,8]=-1.0
d = np.clip(act(Xm),-1,1)-np.clip(bt,-1,1)
print('train obs, grav level: mean |d|', np.abs(d).mean(0).round(3), 'mean d', d.mean(0).round(3))
```