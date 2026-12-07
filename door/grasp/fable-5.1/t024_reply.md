HYPOTHESIS: the target gripper's finger actuator is weaker: the handle displaces relative to the hand purely along the finger-closing axis (gripper-frame d ≈ (0.001, 0.0097, −0.0002) m, equal to the finger-1 opening 0.0101) so finger 1 yields in the normal direction under the pull load and cannot shove the lever aside during the grasp; friction and door load are unchanged

The slip displacement is entirely along the gripper's y (closing) axis with no tangential component, which rules out pad–handle friction and confirms a force-yield of finger 1; the grasp failure in ep 5 is the same weakness (finger 1 cannot push the lever out of its way while opening, so the hand wedges). To see how the policy could compensate, I will characterise the training failures (6/100) and compare them with the target failures: if they are also wedged grasps (finger 1 blocked at ~0.02 near the lever, arm stalled), the approach/open strategy is marginal already and the weaker gripper pushes more episodes over the edge; I will also check how the open-gripper timing (distance at which q0 starts to rise) relates to success in both environments.

```python
fails_tr=np.where(tr['success']==0)[0]; print('train failures', fails_tr, 'returns', np.round(tr['episode_return'][fails_tr],1))
def grasp_summary(o):
    q0=o[:,60]; hq=o[:,13]; d=np.linalg.norm(o[:,10:13],axis=1)
    t_open=np.argmax((q0>0.005)&(np.arange(500)>25))   # gripper starts opening
    d_open=d[t_open]; hy_open=o[t_open,11]; hz_open=o[t_open,12]; hx_open=o[t_open,10]
    q0max=q0[t_open:t_open+30].max()
    return t_open,d_open,hx_open,hy_open,hz_open,q0max,hq[t_open:t_open+60].max()
print('ep | t_open | dist at open | hx hy hz | q0 max after | handle max 60 steps later')
for e in fails_tr:
    print('TRAIN FAIL', e, np.round(grasp_summary(tr['obs'][e]),3))
for e in [5,14,1]:
    print('TARGET FAIL', e, np.round(grasp_summary(tg['obs'][e]),3))
S_tr=np.array([grasp_summary(tr['obs'][e]) for e in range(100)]); S_tg=np.array([grasp_summary(tg['obs'][e]) for e in range(20)])
succ=tr['success'].astype(bool)
print('train success: dist at open mean %.3f (std %.3f); fail: %.3f'%(S_tr[succ,1].mean(),S_tr[succ,1].std(),S_tr[~succ,1].mean()))
print('train success q0max %.3f fail %.3f'%(S_tr[succ,5].mean(),S_tr[~succ,5].mean()))
print('target: dist at open', np.round(S_tg[:,1],3))
print('target: q0max', np.round(S_tg[:,5],3))
```