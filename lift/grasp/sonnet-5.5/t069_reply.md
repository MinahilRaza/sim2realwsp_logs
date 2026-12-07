HYPOTHESIS: a drop or a miss leaves the cube rolled or tilted on the table, and the policy then freezes in an absorbing state (fingers closed on nothing, arm still, a7 positive). Attenuating the tilt inputs (cube_quat x, y) wakes the arm and flips a7 in most of the stuck states once approach-like dynamics are present. Among the stuck cases a7 is positive in 0% (tg15), 11% (tr22), 80% (tr57), 55% (tr65) and 94% (tr89) of draws, so the attenuation alone is not a reliable escape.

A second element is needed, an explicit "gripper closed or half-closed while the cube is far away, so open" rule. This is physically unambiguous. At episode start the fingers are partly closed with the cube about 20 cm away, and the policy already outputs a7 = −1 there.

Before building it I'll check how often such a condition (fs < 60 mm and d > 3.5 cm) occurs in the train and target rollouts, in which phases, and what the original policy does there. If the original a7 is already negative outside stuck and dropped episodes, a gate would only change the stuck states.

```python
d_tr = np.linalg.norm(TR_O[:,:,7:10],axis=2); fs_tr = (TR_O[:,:,56]-TR_O[:,:,57])*1000
d_tg = np.linalg.norm(TG_O[:,:,7:10],axis=2); fs_tg = (TG_O[:,:,56]-TG_O[:,:,57])*1000
for thr_fs, thr_d in [(60,0.035),(60,0.03),(50,0.03),(45,0.03),(30,0.03)]:
    g_tr = (fs_tr<thr_fs)&(d_tr>thr_d); g_tg = (fs_tg<thr_fs)&(d_tg>thr_d)
    # exclude initial steps (<25) where policy opens anyway
    g_tr2=g_tr.copy(); g_tr2[:,:25]=False; g_tg2=g_tg.copy(); g_tg2[:,:25]=False
    ep_tr = g_tr2.any(1); ep_tg = g_tg2.any(1)
    print(f'fs<{thr_fs} & d>{thr_d}: steps train {g_tr2.sum()} in {ep_tr.sum()} eps (succ of those {TR_S[ep_tr].mean():.2f}); target {g_tg2.sum()} steps in {ep_tg.sum()} eps (succ {TG_S[ep_tg].mean() if ep_tg.any() else float("nan"):.2f}); orig a7>0 frac train {np.mean(TR_A[:,:,7][g_tr2]>0):.2f} target {np.mean(TG_A[:,:,7][g_tg2]>0):.2f}')
# detail for (60, 0.035): which episodes and when
g = (fs_tr<60)&(d_tr>0.035); g[:,:25]=False
print('train eps with gate steps:', {int(e): (int(g[e].sum()), int(np.argmax(g[e])), int(TR_S[e])) for e in np.where(g.any(1))[0]})
g2 = (fs_tg<60)&(d_tg>0.035); g2[:,:25]=False
print('target eps with gate steps:', {int(e): (int(g2[e].sum()), int(np.argmax(g2[e])), int(TG_S[e])) for e in np.where(g2.any(1))[0]})
# gate steps at start (<25): original a7?
print('steps<25 with fs<60&d>.035 original a7 mean', TR_A[:,:25,7][(fs_tr[:,:25]<60)&(d_tr[:,:25]>0.035)].mean().round(2))
# in stuck states with fingers open + approach dynamics + q_xy scales
for sc in [1.0,0.5,0.0]:
    outs=[]
    for nm_,e,t in cases:
        O = TG_O if nm_=='tg' else TR_O
        x = normalize(O[e,t]); X = np.tile(x,(300,1)); pick = ap_x[rng.integers(0,len(ap_x),300)]
        X[:,31:45] = pick[:,31:45]; o_open = O[e,t].copy(); o_open[56]=0.04; o_open[57]=-0.04
        X[:,56:58] = normalize(o_open)[56:58]; X[:,58:60]=0
        a = act_with_W0cols(X,[3,4],sc); outs.append(f'{np.mean(a[:,7]>0):.2f}/{a[:,7].mean():+.2f}')
    print(f'OPEN fingers + approach dynamics, q_xy scale {sc}: a7>0 frac/mean ', ' | '.join(outs))
```