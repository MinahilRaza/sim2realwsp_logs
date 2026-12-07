HYPOTHESIS: the target's main extra failure is at the initial grasp (3 of 20 episodes never get the cube above 0.84 m), where the cube slips out of marginal, off-centre or too-high pinch grasps, which a heavier cube makes more likely.

Drop events are similar in both environments (13% vs 10% of episodes), so drops are not the main difference. The main difference is that 3 of 20 target episodes never lift at all (6, 15, 16), whereas their training twins lifted. I'll look at the 9 failing training episodes and at every initial-grasp attempt (finger closing, then lift or not) in both environments, so I can measure the "grasp succeeded at first try" rate and what separates failed attempts (offsets, closing height, timing).

```python
# failure types in training
fails = np.where(~tr['success'])[0]
for e in fails:
    s = tr['is_success'][e].astype(int)
    trans = np.where(np.diff(s)!=0)[0]
    print('train fail ep', e, 'lifted frac %.2f'%s.mean(), 'transitions at', trans.tolist()[:8], 'max cube z %.3f'%tr['obs'][e,:,2].max())
print('target fails:')
for e in np.where(~tg['success'])[0]:
    s = tg['is_success'][e].astype(int)
    trans = np.where(np.diff(s)!=0)[0]
    print(' ep', e, 'lifted frac %.2f'%s.mean(), 'transitions', trans.tolist()[:8], 'max cube z %.3f'%tg['obs'][e,:,2].max())
# first-attempt outcome: cube z at step 130 > 0.84 ?
def first_attempt(d,E):
    z130 = d['obs'][:E,130,2]; return (z130>0.84)
fa_tr = first_attempt(tr,100); fa_tg = first_attempt(tg,20)
print('first attempt success (cube>0.84 at t=130): train %.2f (n=100), train first20 %.2f, target %.2f'%(fa_tr.mean(), fa_tr[:20].mean(), fa_tg.mean()))
# max cube z in first 160 steps
mz_tr = tr['obs'][:,:160,2].max(1); mz_tg = tg['obs'][:,:160,2].max(1)
print('never above 0.84 within first 160: train', (mz_tr<0.84).sum(), '/100 ; target', (mz_tg<0.84).sum(), '/20')
print('train eps with max cube z in 0.825..0.84 (partial lift) :', np.where((mz_tr>0.825)&(mz_tr<0.84))[0], ' target:', np.where((mz_tg>0.825)&(mz_tg<0.84))[0])
```