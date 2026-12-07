HYPOTHESIS: The target adds a constant bias (≈ +1.0 cm in x) plus white noise (σ ≈ 3 mm) to the cube-position observation. The bias is the main failure cause: it shifts the grasp toward the cube's −x edge (target first-lift true x-offsets of −0.027, −0.027 and −0.025 in failed or dropped eps 0, 10 and 18). Noise is a possible secondary cause.

My remembered model of the gripper as a sign-integrator does not fit the data. The integrator state would sit at "mostly open" (median −0.29) while the fingers are clearly closed on the cube, so I'm dropping that assumption. Gripper sign flips in the hold before drops are also no more frequent than normal: 18.5% of held steps have a7 < 0 in both environments, and eps 0/10 had zero negative a7 in the 30 steps before their drop. So the gripper channel is not the main drop mechanism; mis-centred grasps are. Episode 11 is the case not yet explained: its first-lift offset (−0.018) is similar to training ep 11 (−0.0185, a success), yet its first lift came at step 192 instead of 108. I'll look at its timeline next to the training run to see whether noise caused a failed first grasp. I'll also refine the bias estimate directly from the resting-cube comparison with standard errors and check that it is constant across episodes, since that estimate goes into the edit. If ep 11's first attempt shows a premature close or lift triggered by a noisy g2c, noise needs its own treatment; if it is another offset effect, bias correction alone may suffice.

```python
# refined bias estimate: target obs - train obs while cube at rest and untouched (steps 5..70)
seg=slice(5,70)
dd = o_tg[:,seg,cp]-o_tr[:,seg,cp]
per_ep = dd.mean(1); print('per-episode bias means x', per_ep[:,0].round(4))
print('overall bias', dd.reshape(-1,3).mean(0).round(5), 'SE', (dd.reshape(-1,3).std(0)/np.sqrt(dd.shape[0]*dd.shape[1])).round(5))
print('between-episode std of means', per_ep.std(0).round(5), 'expected from noise', (0.003/np.sqrt(65)))
# ep 11 timeline comparison (true g2c estimate = obs - b)
bb=np.array([0.0100,0,0])
for name,o,a,iss,bx in [('train',o_tr,A_tr,tr['is_success'],0*bb),('target',o_tg,A_tg,tg['is_success'],bb)]:
    e=11; print('==',name)
    for t in range(80,200,6):
        print(t,'g2c_true',(o[e,t,g2c]-bx).round(3),'a7 %.2f'%a[e,t,7],'gq %.4f'%o[e,t,56],'eefz %.3f'%o[e,t,47],'cz_obs %.3f'%o[e,t,2],'iss',int(iss[e,t]))
```