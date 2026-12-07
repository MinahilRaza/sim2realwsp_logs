HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m), so its handles and rim sit about 2.8 cm higher and 1.4 cm further out and its body is 2.8 cm wider; the policy's approach is one fixed diagonal motion timed for the training geometry, so it reaches bar-top height while still about 5 cm inside the handle, lands a finger on the rim or bar top and stalls (pressing harder than it would in training, because its shoulder command also depends on absolute height); at steep positive yaw robot1's learned grasp spot beside the pot body is additionally blocked by the wider body; and the absolute hold height leaves a thinner lift margin.

Run 74 adds evidence for the absolute-height part of the diagnosis. With both handles grasped and the pot on the table, the training policy drives upward strongly (robot0 +23.9, robot1 +14.8 mm/step). In the target the original has robot0 pushing down (-10.0) and robot1 only +5.1; B moves this to -1.0 and +11.6, and the final edit to -3.1 and +11.9. Those target states are dominated by two slow episodes (seeds 2 and 21, which sat grasped for 50 and 148 steps), so they are the hard cases, but the direction of B's effect is right. The recorded final hold heights of the target successes are only 10.4 to 15.4 cm, and seed 11 failed at 9.7 cm, so the extra 2.5 cm from B matters. I now audit the saved weights on all recorded data. For each phase (approach, grasped on table, lift, hold) and environment I report how much each group of outputs changes relative to the original (shoulders, other arm joints, grippers), and for the 20 recorded target seeds which are predicted to have both arms entering their handles under the original and under the final weights. I expect large changes only in the two shoulder channels during the approach, moderate B-driven changes in the target grasped phases, and near-zero changes in training outside the approach; the per-seed table should show the recorded failures mostly predicted fixed.

```python
W_fin = current_weights()
def audit(lab, obs, masks):
    a_o = policy_act(W_orig, obs.reshape(-1, 119)).reshape(obs.shape[:2] + (16,)); a_f = policy_act(W_fin, obs.reshape(-1, 119)).reshape(obs.shape[:2] + (16,))
    d = a_f - a_o
    for k, m_ in masks.items():
        dd = d[m_]
        if len(dd) == 0: continue
        sh = np.sqrt(np.mean(dd[:, [1, 9]]**2)); oth = np.sqrt(np.mean(dd[:, [0, 2, 3, 4, 5, 6, 8, 10, 11, 12, 13, 14]]**2)); gr = np.sqrt(np.mean(dd[:, [7, 15]]**2))
        flip = np.mean(np.sign(a_f[m_][:, [7, 15]]) != np.sign(a_o[m_][:, [7, 15]]))
        print(f'  {lab} {k:22s} n={len(dd):6d}: post-clip action change rms: shoulders {sh:.3f} (mean r0 {dd[:, 1].mean():+.3f}, r1 {dd[:, 9].mean():+.3f}) | other joints {oth:.3f} | grippers {gr:.3f}, gripper sign flips {flip:.3f}')
T_ = np.arange(500)[None, :]
audit('TRAIN ', obs_tr, dict(approach_t0_12=(T_ <= 12) & np.ones((100, 1), bool), approach_t13_30=(T_ >= 13) & (T_ <= 30) & np.ones((100, 1), bool), grasped_on_table=M_tr['grasp'], lift=M_tr['lift'], hold=M_tr['hold']))
audit('TARGET', obs_tg, dict(approach_t0_12=(T_ <= 12) & np.ones((20, 1), bool), approach_t13_30=(T_ >= 13) & (T_ <= 30) & np.ones((20, 1), bool), grasped_on_table=M_tg['grasp'], lift=M_tg['lift'], hold=M_tg['hold']))
print('per recorded target seed: recorded outcome | predicted (contact model) entered r0/r1 original -> final | clean first touchdown r0/r1 final')
n_fix = 0; n_fail = 0
for e_ in np.argsort(sds):
    sd_ = sds[e_]; o0_ = CR['orig']['TARGET']['t_enter'][0][sd_] >= 0; o1_ = CR['orig']['TARGET']['t_enter'][1][sd_] >= 0
    f0_ = ct2['TARGET']['t_enter'][0][sd_] >= 0; f1_ = ct2['TARGET']['t_enter'][1][sd_] >= 0
    c0_ = fz2['TARGET']['clean'][0][sd_]; c1_ = fz2['TARGET']['clean'][1][sd_]
    if not succ_t[e_]: n_fail += 1; n_fix += int(f0_ and f1_)
    print(f'  seed {sd_:2d} yaw {yr_tg[e_]:+6.1f} recorded {"S" if succ_t[e_] else "F"} (g0 {pf_tg[e_, 2]:4d}, g1 {pf_tg[e_, 3]:4d}) | orig {int(o0_)}/{int(o1_)} -> final {int(f0_)}/{int(f1_)} (t {ct2["TARGET"]["t_enter"][0][sd_]}/{ct2["TARGET"]["t_enter"][1][sd_]}) | clean {int(c0_)}/{int(c1_)}')
print(f'recorded failures predicted to have both arms entered under the final edit: {n_fix}/{n_fail}; recorded successes: {sum(int((ct2["TARGET"]["t_enter"][0][sds[e_]] >= 0) and (ct2["TARGET"]["t_enter"][1][sds[e_]] >= 0)) for e_ in range(20) if succ_t[e_])}/{succ_t.sum()}')
```