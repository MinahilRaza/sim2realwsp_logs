HYPOTHESIS: two linked effects. (1) robot0's gripper moves at about 0.55x speed in the target, so the network's speed-dependent "wait while closing" brake is too weak and the lift starts before robot0's grasp is secure, giving worse grasp geometry. (2) During the long hold, the policy's close commands, especially robot1's a[15], hover around zero and flip sign. In the shifted target holding states they drift negative and the pot is released.

In seed 56 the drop was not a passive slip. Robot1's command fell into a +, -, - pattern (about +0.57, -0.1, -0.05), and the sign-based ramp gradually opened robot1's fingers (gap 0.038 → 0.041). At step 289 a[15] went to -0.35 and then -1 and the handle came free. Robot0 held on (gap 0.0212, unchanged). So late drops can come from the policy's own marginal gripper command on the unaffected robot, which reacts to a holding state shifted by robot0's different grasp. Next I will check whether this is a general pattern. For every late drop (target 56, 72, 79, 11, 68; training failures 11, 68), I will find which robot's gap opened first and whether its command had turned negative. I will also compare the distribution of a[7] and a[15] while holding (both grasped, pot up) between the environments, and the fraction of hold steps with negative commands.

```python
def drop_analysis(d, e):
    o=d['obs'][e]; a=d['actions'][e]; z=o[:,2]-0.87
    up = z>0.05
    # last transition from up to down
    tr_ = np.where(up[:-1]&~up[1:])[0]
    if len(tr_)==0: return None
    td = tr_[-1]
    g0=o[:,65]-o[:,66]; g1=o[:,115]-o[:,116]
    w = slice(td-12, td+2)
    return td, np.round(a[w,7],2), np.round(a[w,15],2), np.round(g0[w],4), np.round(g1[w],4)
for s in [56,72,79,11,68,73]:
    e=list(seeds_tg).index(s); r=drop_analysis(tg,e)
    if r: print('TARGET seed',s,'drop at',r[0],'\n a7',r[1],'\n a15',r[2],'\n g0',r[3],'\n g1',r[4])
for s in [11,68]:
    r=drop_analysis(tr,s); print('TRAIN seed',s,'drop at',r[0],'\n a7',r[1],'\n a15',r[2],'\n g0',r[3],'\n g1',r[4])
def hold_cmd(d,nE):
    A7=[];A15=[]
    for e in range(nE):
        o=d['obs'][e]; a=d['actions'][e]; ph=d['phases'][e]
        m = ph[:,4] & (np.arange(500)>100)
        A7.append(a[m,7]); A15.append(a[m,15])
    A7=np.concatenate(A7); A15=np.concatenate(A15)
    return A7, A15
for nm,d,nE in [('train',tr,100),('target',tg,20)]:
    A7,A15=hold_cmd(d,nE)
    print(nm,'hold steps',len(A7),'a7<0 frac %.3f a15<0 frac %.3f'%((A7<0).mean(),(A15<0).mean()),' a7 pct',np.percentile(A7,[5,25,50]).round(2),' a15 pct',np.percentile(A15,[5,25,50]).round(2))
```