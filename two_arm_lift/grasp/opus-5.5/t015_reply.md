HYPOTHESIS: the policy's arm sequence is timed for an 8-step gripper close, and robot0's target gripper needs about 16. The arms lift before robot0 has a secure grasp, and the half-closed robot0 gripper is sometimes read as a failed grasp and reopened.

The counterfactual shows that the network does read robot0's gripper state for lift timing. A larger gap reduces robot0's lift drive somewhat (-0.00002 to -0.00007 per step against a mean of 0.000054). A closing finger velocity (-0.039 m/s, 2.7 SD of the normalised input) cuts it much more (-0.00011), turning the lift into a slight push down. So "fingers still moving" means "wait". Next I will measure the timing chain per episode in both environments: robot0 close-command onset, robot0 gap closed (< 0.03), robot1 closed, and pot lift onset (z > 5 mm). This shows how much later robot0 closes in the target and whether the lift waits for it. Then I can compare training episodes where robot0 happened to close late, to see whether the policy waits in those cases.

```python
def timing(d, e):
    o=d['obs'][e]; a=d['actions'][e]
    g0=o[:,65]-o[:,66]; g1=o[:,115]-o[:,116]; z=o[:,2]-o[0,2]
    def first(cond, start=0):
        w=np.where(cond[start:])[0]; return int(w[0])+start if len(w) else -1
    # close onset: first t>=5 where a7>0 and next 3 also >0, after gap>0.07
    t_open0 = first(g0>0.07); t_open1=first(g1>0.07)
    c0 = first((a[:,7]>0)&(np.r_[a[1:,7],0]>0)&(np.r_[a[2:,7],0,0]>0), max(t_open0,0))
    c1 = first((a[:,15]>0)&(np.r_[a[1:,15],0]>0)&(np.r_[a[2:,15],0,0]>0), max(t_open1,0))
    k0 = first(g0<0.03, c0); k1 = first(g1<0.03, c1)
    tl = first(z>0.005)
    return dict(c0=c0,k0=k0,c1=c1,k1=k1,lift=tl)
T_tr = pd.DataFrame([timing(tr,e) for e in range(100)]); T_tg = pd.DataFrame([timing(tg,e) for e in range(20)], index=seeds_tg)
T_trm = T_tr.loc[seeds_tg]
both = T_tg.join(T_trm, rsuffix='_tr'); both['succ_tg']=tg['success']; both['succ_tr']=tr['success'][seeds_tg]
both['dk0']=both.k0-both.c0; both['dk0_tr']=both.k0_tr-both.c0_tr; both['lift-k0']=both.lift-both.k0; both['lift-k0_tr']=both.lift_tr-both.k0_tr
print(both.to_string())
print('train all: close duration robot0', np.median(T_tr.k0-T_tr.c0), 'robot1', np.median(T_tr.k1-T_tr.c1), ' lift - k0 median', np.median(T_tr.lift-T_tr.k0))
```