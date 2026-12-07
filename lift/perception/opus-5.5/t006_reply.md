HYPOTHESIS: The drops come with a period-2 oscillation of the policy's own output. The arm actions (e.g. joint 3: +0.88, −0.92, +0.71, …) and the gripper command (1.0, 0.0, 1.0, 0.0, …) flip every step while the cube is held. The cause is either the cube-position noise being amplified by the network or a changed action-to-motion response in the target creating a feedback limit cycle.

Run 5 showed that just before each drop (target eps 0, 10, 11, 18) the actions alternate sign almost every step with large amplitude. a[7] swings between ~1 and ~0 or even negative values, and the fingers then slip open (gq falling from 0.007 to 0.003 within 3 steps after the drop). The observed g2c while holding is about −0.02 m in x; I need training values to know whether that is unusual. Now I'll quantify the oscillation in both environments during the hold phase (steps where the cube is lifted). I'll compute the per-joint step-to-step action-change magnitude and the lag-1 autocorrelation (strongly negative means alternating). I'll also compare the mean observed g2c while held. If the target shows much larger alternation than training at the same phase, the oscillation is a target-specific effect. If the mean held g2c_x is ~1 cm larger in the target, that supports a sensor bias rather than a physically shifted cube.

```python
def hold_stats(o,a,iss):
    m = iss.astype(bool)
    da = np.abs(np.diff(a,axis=1))  # [E,T-1,8]
    mm = m[:,1:]&m[:,:-1]
    res = {}
    res['mean|da| per dim'] = da[mm].mean(0)
    # lag-1 autocorr of action within hold
    a0=a[:,:-1][mm]; a1=a[:,1:][mm]
    res['lag1 corr'] = np.array([np.corrcoef(a0[:,j],a1[:,j])[0,1] for j in range(8)])
    res['mean a'] = a[m].mean(0); res['std a']=a[m].std(0)
    res['g2c held mean'] = o[m][:,g2c].mean(0); res['g2c held std']=o[m][:,g2c].std(0)
    res['gq held mean'] = o[m][:,56:58].mean(0)
    return res
for name,o,a,iss in [('train(100)',tr['obs'],A_tr,tr['is_success']),('target',o_tg,A_tg,tg['is_success'])]:
    print(name)
    for k,v in hold_stats(o,a,iss).items(): print('  ',k,np.round(v,3))
# also pre-grasp approach phase (steps 0-80)
for name,o,a in [('train',tr['obs'],A_tr),('target',o_tg,A_tg)]:
    da=np.abs(np.diff(a[:,:80],axis=1)).mean((0,1)); print(name,'approach mean|da|',da.round(3))
```