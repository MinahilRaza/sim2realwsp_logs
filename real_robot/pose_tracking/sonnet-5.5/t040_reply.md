HYPOTHESIS: The failure is a limit cycle created by the policy's velocity feedback (arm_qd and tip_vel inputs) meeting the real arm's roughly 50 ms of extra lag; a second, smaller problem is a standing error of a few centimetres that already exists with the body frozen in training.

Scaling the velocity input weights confirms the cause. On the target surrogate, success on the diverse goals goes from 2/100 to 16, 72 and 96/100 at factors 0.75, 0.5 and 0.25, and late speed falls from 0.81 to 0.003 m/s. The training surrogate does not suffer (93/100 original, 95/100 edited). The remaining failures are goal 0 and marginal distances, which come from a static error rather than oscillation. I will look at that static error across the 100 diverse goals in the recorded data and in the edited surrogate, to see whether it is a systematic, goal-independent bias (as expected if the arm relies on the body to lower itself) or goal-specific.

```python
errs_rec=[]; goals_b=[]; acts=[]
for i in range(100):
    n=tr['length'][i]
    if n<400: continue
    e=tr['obs'][i,350:400][:,OBS_FIELDS['hist5_err5']].mean(0)/5
    errs_rec.append(e); goals_b.append(tr['obs'][i,0,OBS_FIELDS['hist5_target_b']]); acts.append(tr['actions'][i,350:400].mean(0))
errs_rec=np.array(errs_rec); goals_b=np.array(goals_b); acts=np.array(acts)
print('recorded train late err (goal - tip) mean', np.round(errs_rec.mean(0),4), 'std', np.round(errs_rec.std(0),4), 'median', np.round(np.median(errs_rec,0),4))
print('percentiles z', np.round(np.percentile(errs_rec[:,2],[5,25,50,75,95]),3), 'x', np.round(np.percentile(errs_rec[:,0],[5,25,50,75,95]),3), 'y', np.round(np.percentile(errs_rec[:,1],[5,25,50,75,95]),3))
print('dist percentiles', np.round(np.percentile(np.linalg.norm(errs_rec,axis=1),[10,25,50,75,90,95]),3))
print('mean action rows 6-8', np.round(acts[:,6:].mean(0),2), 'std', np.round(acts[:,6:].std(0),2))
# correlation with goal position
A_=np.c_[np.ones(len(goals_b)), goals_b]
coef,*_=np.linalg.lstsq(A_, errs_rec, rcond=None)
res_=errs_rec-A_@coef
print('linear in goal: coef\n', np.round(coef,3), '\nresid std', np.round(res_.std(0),4))
# same for target recorded, late mean per rollout
et=[tg['obs'][i,tg['length'][i]-100:tg['length'][i]][:,OBS_FIELDS['hist5_err5']].mean(0)/5 for i in range(20)]
print('target late err by goal', [np.round(np.mean([et[i] for i in range(20) if tg['goal_id'][i]==g],0),3).tolist() for g in range(4)])
tr_by=[np.round(errs_rec[0:0].sum(0),3)]
print('train late err by goal', [np.round(tr['obs'][g,350:400][:,OBS_FIELDS['hist5_err5']].mean(0)/5,3).tolist() for g in range(4)])
# edited surrogate (vel x0.25)
W25 = edit_vel(0.25,0.25)
o = sim_tg2(W25, init=init_tr, idx=np.arange(100))
w=(o['TM']>7.0)&(o['TM']<=8.0)
tipf = fk_batch(np.concatenate([o['Q'][w].mean(0), np.zeros((100,1))],1))
es = init_tr['tgt']-tipf
print('sim target (vel x0.25) late err mean', np.round(es.mean(0),4), 'std', np.round(es.std(0),4), 'dist pct', np.round(np.percentile(np.linalg.norm(es,axis=1),[10,25,50,75,90,95]),3))
```