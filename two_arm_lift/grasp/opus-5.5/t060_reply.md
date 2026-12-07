HYPOTHESIS: In the target environment robot0's gripper opens and closes about 0.53x as fast as in training, while both arms keep the training timing of their lift (robot1's own gripper is normal). Robot0 therefore loses synchrony and is still closing when the lift begins, so the grasp slips or is off-centre.

Run 58 shows how the policy gates its lift. No single input group flips it; the gate is carried by finger and joint velocities.
- **Robot0's lift** depends mainly on robot0's own finger velocity: swapping it to the training mean drops robot0's vertical drive from +0.87 to +0.13 mm/step.
- **Robot1's lift** depends mainly on robot1's own finger velocity: +0.78 → +0.33.
- **Joint velocities** sustain the motion once it has started.

So each arm waits for its own fingers, and the two arms are coordinated only because both grippers normally close together. In the target, robot1 closes on time and lifts, while robot0 lags. A "robot1 waits for robot0" fix would add cross-arm coupling the policy never learned, which would be an override. Restoring the synchrony of the two closures, as F1g does, makes the policy's own computation work again.

The direct offline check is this synchrony. Using the target gripper model on the 100 training and 20 target trajectories, I will compare when robot0's fingers would be closed (gap < 0.03) with the recorded robot1 grasp time, against the training reference (recorded grasp0 minus grasp1). I also list the per-episode results for the env-caused failures.

The hypothesis predicts the original lag of about +6-7 steps, and that F1g brings it back to the training median of about 0.

```python
def t_closed_sim(W, O, r, a):
    gs=sim_gripper(W,O,r,a)[0]; return first_below(gs,0.03,5)
def first_true(ph, col):
    out=np.full(ph.shape[0],-1)
    for e in range(ph.shape[0]):
        w=np.where(ph[e,:,col])[0]; out[e]=w[0] if len(w) else -1
    return out
g1_tr=first_true(ph_tr,3); g1_tg=first_true(ph_tg,3); g0_tr=first_true(ph_tr,2)
ok=(g0_tr>=0)&(g1_tr>=0); print('TRAIN reference recorded grasp0-grasp1 (steps): med/p10/p90', np.percentile((g0_tr-g1_tr)[ok],[50,10,90]))
ref_tc=t_closed_sim(W_orig,obs_tr,0.211,0.318); ok=(ref_tc>=0)&(g1_tr>=0); print('TRAIN gripper model: t_closed0 - grasp1: med/p10/p90', np.percentile((ref_tc-g1_tr)[ok],[50,10,90]))
for nm,W in [('orig',W_orig),('F1 const',W_F1),('F1g',Wg2)]:
    tc_a=t_closed_sim(W,obs_tr,0.111,0.263); ok=(tc_a>=0)&(g1_tr>=0)
    tc_b=t_closed_sim(W,obs_tg,0.111,0.263); okb=(tc_b>=0)&(g1_tg>=0)
    print(f'{nm:8s} TARGET gripper on train traj: t_closed0 - grasp1 med/p10/p90 {np.percentile((tc_a-g1_tr)[ok],[50,10,90])} | on target traj {np.percentile((tc_b-g1_tg)[okb],[50,10,90])}')
tco=t_closed_sim(W_orig,obs_tg,0.111,0.263); tcg=t_closed_sim(Wg2,obs_tg,0.111,0.263); tcr=t_closed_sim(W_orig,obs_tr[seeds_tg],0.211,0.318)
print('seed succ | grasp1(tg) | t_closed0: train twin(train gripper), target orig, target F1g | lift start tg')
for i,s in enumerate(seeds_tg): print(f'{s:3d}  {tg["success"][i]:d}  | {g1_tg[i]:4d} | {tcr[i]:4d} {tco[i]:4d} {tcg[i]:4d} | {ls_tg[i]:4d}')
```