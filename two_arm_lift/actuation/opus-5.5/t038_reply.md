HYPOTHESIS: robot0's joint damping is halved in the target environment (confirmed: open-loop replay of the recorded target actions through the identified per-joint target plant tracks robot0's joints to 0.003 rad after 10 steps, vs 0.023 with the training plant). This makes its commanded approach faster and underdamped, so it bumps the pot and spoils grasps.

The per-joint plants are accurate open-loop. With them, recorded training trajectories are reproduced to 0.0012 rad at step 10 and target trajectories to 0.0034 rad. The opposite pairings are 7–18x worse, which strongly confirms the diagnosis. The closed-loop rollouts still drift 1.6–3.5 cm by steps 10–15, so some observation field I recompute or freeze must be shifting the policy's actions. The prime suspects are the joint_acc model, which explained recorded accelerations poorly on several joints, and the frozen gripper finger fields. I will do teacher-forced checks on recorded states from the first 20 steps. For each, I replace only one field group with its model value and measure how much the policy's actions change: (a) joint_acc from the controller model kp·(goal − q) − kd·v, (b) gripper qpos/qvel frozen at step 0, (c) the FK-recomputed eef fields. A field group that changes actions by much more than about 0.01 is the cause of the drift, and I can then improve or avoid it.

```python
def teacher_forced(d, params0, params1, t_range=range(1,20)):
    out = {'acc':[], 'grip':[], 'fk':[]}
    for e in range(d['obs'].shape[0]):
        for t in t_range:
            o_ = d['obs'][e,t].astype(float); a_rec = act(W, o_[None])[0]
            # acc model
            o2 = o_.copy()
            for r, P in [(0, params0), (1, params1)]:
                R_ = ROB[r]; qprev = d['obs'][e,t-1,R_['q']]; uprev = 0.05*d['actions'][e,t-1,R_['ao']:R_['ao']+7]
                o2[R_['a']] = P[:,0]*(qprev + uprev - o_[R_['q']]) - P[:,1]*o_[R_['v']]
            out['acc'].append(np.abs(act(W,o2[None])[0]-a_rec).mean())
            o3 = o_.copy(); o3[65:69] = d['obs'][e,0,65:69]; o3[115:119] = d['obs'][e,0,115:119]
            out['grip'].append(np.abs(act(W,o3[None])[0]-a_rec).mean())
            o4 = recompute(recompute(o_, 0, o_[19:26], o_[40:47], o_[47:54]), 1, o_[69:76], o_[90:97], o_[97:104])
            out['fk'].append(np.abs(act(W,o4[None])[0]-a_rec).mean())
    return {k: round(float(np.mean(v_)),4) for k,v_ in out.items()}
print('train  :', teacher_forced(tr, PJ[('train',0)], PJ[('train',1)]))
print('target :', teacher_forced(tg, PJ[('target',0)], PJ[('target',1)]))
# how well does the acc model fit recorded acc in early steps
for name, d, P0 in [('train',tr,PJ[('train',0)]),('target',tg,PJ[('target',0)])]:
    q=d['obs'][:,:21,19:26]; v=d['obs'][:,:21,40:47]; acc=d['obs'][:,:21,47:54]; u=0.05*d['actions'][:,:21,0:7]
    accm = P0[:,0]*(q[:,:-1]+u[:,:-1]-q[:,1:]) - P0[:,1]*v[:,1:]
    print(name, 'early-step acc model R2 per joint', np.round(1-((acc[:,1:]-accm)**2).mean((0,1))/acc[:,1:].var((0,1)),3), ' recorded acc std', np.round(acc[:,1:].std((0,1)),3))
print('gripper qpos range first 15 steps train:', np.round(np.ptp(tr['obs'][:,:15,65:67],axis=1).mean(),4))
```