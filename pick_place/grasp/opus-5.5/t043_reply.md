HYPOTHESIS: The target gripper's command ramp is about 3x slower, which causes two failures. On release, the fingers open about 20 steps after the open command instead of 7, so the carton lands about 6-10 cm further along the carry path. In seeds 4 and 17 the open command also comes late, so the carton lands outside the compartment.

Run 41 showed that in the successful target episodes the open command still starts near x≈0.08-0.10, as in training. The fingers then open 16-22 steps later, so the carton lands at x≈-0.005 to -0.056 instead of 0.01-0.06. That is close to the -0.095 edge, so target successes have a small margin. In the dropped seeds 4 and 17, the open command starts 22-28 steps after carry onset, versus about 4 in training, at x≈-0.05. The 20-step dead time then puts the carton at x≈-0.17.

I now want to know which inputs keep a7 positive in those late cases. For each, I swap feature groups from the training state at release onset into the target carry state. If one group (e.g. eef/milk height, milk_to_eef, gripper width, joint velocity) flips a7 negative, that group is the release trigger that differs in the target. A diffuse result, with no single group flipping a7, would point to a trajectory or path difference instead.

```python
groups = {
 'm2e_pos':list(range(0,3)),'m2e_quat':list(range(3,7)),'milk_pos':list(range(7,10)),'milk_quat':list(range(10,14)),
 'joint_pos':list(range(14,35)),'joint_vel':list(range(35,42)),'joint_acc':list(range(42,49)),
 'eef_pos':list(range(49,52)),'eef_quat':list(range(52,60)),'grip_qpos':[60,61],'grip_qvel':[62,63]}
def swap_test(Wset, o_tg, o_tr):
    base = acts(Wset, o_tg[None])[0,7]; ref = acts(Wset, o_tr[None])[0,7]
    out = {'base':round(float(base),2),'ref':round(float(ref),2)}
    for g,idx in groups.items():
        o = o_tg.copy(); o[idx]=o_tr[idx]
        out[g]=round(float(acts(Wset,o[None])[0,7]),2)
    return out
for s, ttg_list, ttr in [(4,[200,205,210,215],176),(17,[185,190,195,200],165)]:
    e = int(np.where(seeds_tg==s)[0][0])
    for ttg in ttg_list:
        o_tg = tg['obs'][e,ttg]; o_tr = tr['obs'][s,ttr]
        print(s, ttg, 'tg milk',np.round(o_tg[7:10],3),'eef',np.round(o_tg[49:52],3),'m2e',np.round(o_tg[0:3],3))
        print('   swap', swap_test(Wo,o_tg,o_tr))
    print('   tr ref milk',np.round(o_tr[7:10],3),'eef',np.round(o_tr[49:52],3),'m2e',np.round(o_tr[0:3],3), 'gq', np.round(o_tr[60:62],4))
    print('   tg gq', np.round(tg['obs'][e,ttg_list[-1],60:62],4))
```