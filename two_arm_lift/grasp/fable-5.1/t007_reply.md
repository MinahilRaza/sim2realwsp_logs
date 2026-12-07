HYPOTHESIS: Robot0's gripper closes more slowly in the target (command-to-closed lag ~10 steps vs 7, slower initial finger response), so by the time the fingers close the arm has already moved on (up/away), and the handle is caught off-centre near the fingertips; this marginal grasp (grasp0 flag mostly off, d0 ≈ 2.4 cm) slips out during the hold.

The timing table confirms robot0's lag doubles in its initial response (lag0 9-15 steps vs 6-9 in training; robot1 unchanged at 5-7) and that in the target the grasp0 flag is off for most of the hold in all failing episodes (frac 0-0.05 for seeds 53, 56, 73, 79, 11, 72) while robot1's grasp is normal. I now examine the grasp geometry: the handle-to-grip-site vector (especially its vertical component and horizontal offset) at the moment robot0's fingers close and during the hold, train vs target, for all episodes. If the hypothesis is right the handle should sit lower relative to the grip site (eef already rising) in the target when the fingers close, and the hold-phase offset should be systematically larger. This tells me whether the fix should be "close earlier" or "wait before lifting".

```python
def geom(obs, acts, T, label):
    rows=[]
    for e in range(obs.shape[0]):
        o=obs[e]; f0=int(T.fing0[e]); lift=int(T.lift[e])
        if f0<0: continue
        v = fld(o,'gripper0_to_handle0'); eef=fld(o,'robot0_eef_pos'); h=fld(o,'handle0_xpos')
        v1 = fld(o,'gripper1_to_handle1')
        # eef motion between close command and finger closure
        c0=int(T.close0[e])
        rows.append(dict(e=e, dz_close=v[f0,2], dxy_close=np.linalg.norm(v[f0,:2]), eefz_rise_c0_f0=eef[f0,2]-eef[c0,2], eefxy_move_c0_f0=np.linalg.norm(eef[f0,:2]-eef[c0,:2]),
                         dz_hold=v[200:400,2].mean(), dxy_hold=np.linalg.norm(v[200:400,:2],axis=1).mean(), d0_hold=np.linalg.norm(v[200:400],axis=1).mean(),
                         dz1_hold=v1[200:400,2].mean(), d1_hold=np.linalg.norm(v1[200:400],axis=1).mean(), g0q_hold=fld(o,'robot0_gripper_qpos')[200:400,0].mean()))
    D=pd.DataFrame(rows); print(label); print(D.median(numeric_only=True).round(4)); return D
G_tr = geom(tr['obs'], tr['actions'], T_tr, 'TRAIN all'); 
G_tg = geom(tg['obs'], tg['actions'], T_tg, 'TARGET all')
G_tg['seed']=seeds_tg[G_tg.e.values]; G_tg['succ']=tg['success'][G_tg.e.values]
print(G_tg.round(4).to_string())
print('train matched'); print(G_tr.set_index('e').loc[[s for s in seeds_tg if s in G_tr.e.values]].round(4).to_string())
```