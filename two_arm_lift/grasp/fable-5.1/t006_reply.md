HYPOTHESIS: Robot0's gripper closes about twice as slowly in the target (same final grip force), so when the policy starts the lift — timed as in training — robot0's fingers have not yet closed on the handle; the handle is caught off-centre near the fingertips (grasp0 flag mostly off, d0 ≈ 2.5 cm instead of 1.4 cm) and later slips out, after which the policy, in an out-of-distribution state, opens both grippers.

Seed 79 shows the mechanism: during the hold, robot0's finger position creeps (0.0202→0.0199) and at step 298 the fingers snap shut (qvel −0.07 m/s) with d0 jumping from 0.027 to 0.097 — the handle slipped out of robot0's fingers; the policy's open commands come only afterwards as a reaction. Finger positions under load are similar in both environments (0.019 vs 0.021), so the grip force seems unchanged; the change is speed. I now quantify timing across all episodes: when robot0's close command starts, when its fingers actually close (q < 0.025), when the lift begins, and when grasp0 is first registered — in training vs target. If the hypothesis holds, the command-to-closed lag should roughly double in the target and the lift should start before robot0's fingers are closed, whereas in training the fingers are closed before the lift.

```python
def timing(obs, acts, ph):
    E = obs.shape[0]; rows=[]
    for e in range(E):
        o=obs[e]; a=acts[e]
        potz=fld(o,'pot_pos')[:,2]; g0=fld(o,'robot0_gripper_qpos')[:,0]; g1=fld(o,'robot1_gripper_qpos')[:,0]
        def onset(sig, thr=5):
            # first t>=10 with sig true for thr consecutive steps
            for t in range(10, 490):
                if sig[t:t+thr].all(): return t
            return -1
        c0 = onset(a[:,7] > 0); c1 = onset(a[:,15] > 0)
        f0 = onset(g0 < 0.025, 3); f1 = onset(g1 < 0.025, 3)
        lift = onset(potz > 0.875, 3)
        rows.append(dict(close0=c0, close1=c1, fing0=f0, fing1=f1, lift=lift, grasp0=ph[e][:,2].argmax() if ph[e][:,2].any() else -1,
                         grasp1=ph[e][:,3].argmax() if ph[e][:,3].any() else -1, g0q_at_lift=g0[lift] if lift>0 else np.nan, g1q_at_lift=g1[lift] if lift>0 else np.nan,
                         grasp0_frac_hold = ph[e][150:,2].mean(), grasp1_frac_hold=ph[e][150:,3].mean()))
    return pd.DataFrame(rows)
T_tr = timing(tr['obs'], tr['actions'], ph_tr); T_tg = timing(tg['obs'], tg['actions'], ph_tg)
T_tr['succ']=tr['success']; T_tg['succ']=tg['success']; T_tg['seed']=seeds_tg
T_tr['lag0']=T_tr.fing0-T_tr.close0; T_tr['lag1']=T_tr.fing1-T_tr.close1; T_tg['lag0']=T_tg.fing0-T_tg.close0; T_tg['lag1']=T_tg.fing1-T_tg.close1
T_tr['lift_minus_fing0']=T_tr.lift-T_tr.fing0; T_tg['lift_minus_fing0']=T_tg.lift-T_tg.fing0
pd.set_option('display.width',250)
print('TRAIN medians'); print(T_tr[(T_tr.lift>0)].median(numeric_only=True).round(3))
print('TRAIN matched seeds'); print(T_tr.loc[seeds_tg].to_string())
print('TARGET'); print(T_tg.to_string())
```