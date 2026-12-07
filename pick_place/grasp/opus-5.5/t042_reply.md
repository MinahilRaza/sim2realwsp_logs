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