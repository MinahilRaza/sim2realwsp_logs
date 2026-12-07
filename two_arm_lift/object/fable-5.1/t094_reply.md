HYPOTHESIS: The target pot body is ~1.2x larger (handles 2.8 cm higher, 1.4 cm further out); the policy's feed-forward descent brings the fingertips onto the top of the handle loop earlier (while the down command is still strong) and further inboard than in training, where the hand wedges by friction instead of sliding onto the bar as it does in training.

The quasi-static contact-force estimate does not separate the cases (tangential/normal ≈ 0.75 in both training recoveries and target failures), but target failures press down harder at contact (median normal 8.2 N vs 4.8 N in training recoveries) because the contact happens earlier in the descent profile; the exact wedging mechanism (friction vs. a fingertip catching a member edge) cannot be resolved from the data, but the empirical fact is clear: in the target the hand stays completely still for 60+ steps, whereas the identical contact state in training resolves in 1–10 steps. The float directly removes the normal force, which is the right lever either way. One robustness flaw I found: the gate fires at t=0 in 5/20 target arms (home pose 3.6–3.8 cm above the higher handle, arm still) for 1–3 steps; the gripper is still half-open there (qpos 0.021) whereas at all real stalls it is fully open (0.035–0.041), so a "gripper open" condition would cleanly exclude it and also any closed-finger states. I will check how many cheap layer-0 units remain (cost0/cost1 arrays), and quantify the t=0 burst's effect on the action before deciding whether to add this condition.

```python
cost0_ = np.load('/work/cost0.npy'); cost1_ = np.load('/work/cost1.npy')
order0_ = np.argsort(cost0_); print('cheapest layer0 units:', order0_[:16], np.round(cost0_[order0_[:16]],4))
order1_ = np.argsort(cost1_); print('cheapest layer1 units:', order1_[:8], np.round(cost1_[order1_[:8]],4))
used0 = [A0,B0,C0,Cp0,A1,B1,C1,Cp1,LU]; print('used layer0', used0, 'gates', G0, G1)
# t=0 burst effect: edited vs original action at t=0..3 in target episodes where gate on at t=0
Worig = {n: load_original(n) for n in NAMES}
for e in range(20):
    for r,garr in ((0,g0_tg),(1,g1_tg)):
        if garr[e,0]>0:
            sl = slice(0,8) if r==0 else slice(8,16)
            ao = policy_act(Worig, O_tg[e,:4]); an = policy_act(Wcur, O_tg[e,:4])
            print('seed',int(tg['seed'][e]),'arm',r,'gate t0..3',np.round(garr[e,:4],2),'gq',np.round(O_tg[e,0,65 if r==0 else 115],4))
            print('   orig a', np.round(ao[:,sl][:,[0,1,3,5]],2).tolist()); print('   new  a', np.round(an[:,sl][:,[0,1,3,5]],2).tolist())
# how many TRAIN episodes have gate on at t=0 and the rel_up at t=0 distribution in train/target
print('train gate on at t=0:', int((g0_tr[:,0]>0).sum()), int((g1_tr[:,0]>0).sum()), ' rel_up t0 train arm0 range', np.round([O_tr[:,0,15].min(),O_tr[:,0,15].max()],3), ' target', np.round([O_tg[:,0,15].min(),O_tg[:,0,15].max()],3), np.round([O_tg[:,0,18].min(),O_tg[:,0,18].max()],3))
```