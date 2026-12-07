HYPOTHESIS: the target's 2-step delay and lower arm stiffness shrink the policy's margin, so only the episodes whose door placement or rotation is less favourable fall into the stall basin; the damping loop chatters in both environments, and chatter alone does not separate stalls from successes.

The chatter metrics do not separate the stalled from the successful target episodes (the gripper command variation is 0.49 against 0.51), and the gripper command is even more jumpy in training (0.86). So the gripper chatter is not what decides success. The sweep speed is lower in the target (mean |joint velocity| 0.047 against 0.063). What does separate the groups is the geometry at the turn (q1, handle-to-eef z). So I'll check whether the initial state (door position and rotation, arm start) predicts which target episodes stall, since the matched training episodes all succeed (except 11); a systematic dependence would show how much margin the policy has and which direction the fix has to push.

```python
def door_feats(O,e):
    o=O[e,0]
    dp=o[0:3]; hp=o[3:6]
    rel=hp-dp
    rot=np.arctan2(rel[1],rel[0])
    return dp[0],dp[1],rel[0],rel[1],rel[2],rot, o[10],o[11],o[12]
print('ep  outcome  door_x door_y  rel_x rel_y rel_z  rotangle  h2e0 xyz')
for e in range(20):
    f=door_feats(O_tg,e)
    print(e, ('succ' if tg['success'][e] else 'FAIL'), 'tr:','ok ' if tr['success'][e] else 'FAIL', np.round(f,3))
fe=np.array([door_feats(O_tg,e) for e in range(20)])
st=np.array([e in tg_st for e in range(20)]); ok=np.array([tg['success'][e]==1 for e in range(20)])
names_f=['door_x','door_y','rel_x','rel_y','rel_z','rot','h2e_x','h2e_y','h2e_z']
for i,n in enumerate(names_f):
    print(f'{n:7s} stall mean {fe[st,i].mean():.3f}  ok mean {fe[ok,i].mean():.3f}  (std all {fe[:,i].std():.3f})')
# all 100 train eps: relation between initial door features and train success/ handle time
fe_tr=np.array([door_feats(Otr_all,e) for e in range(100)])
print('train: initial door_y corr w/ time of handle>1.0:')
t1=np.array([ (np.where(Otr_all[e,:,13]>1.0)[0][0] if (Otr_all[e,:,13]>1.0).any() else np.nan) for e in range(100)])
m=~np.isnan(t1)
for i,n in enumerate(names_f): print(n, np.corrcoef(fe_tr[m,i],t1[m])[0,1].round(2))
```