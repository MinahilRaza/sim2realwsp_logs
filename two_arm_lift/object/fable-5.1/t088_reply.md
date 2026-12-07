HYPOTHESIS: The target pot body is ~1.2x larger (handles 2.8 cm higher, 1.4 cm further out); the policy's descent is feed-forward (ignores height inputs) so the fingertips land on top of the handle loop while still 4–9 cm inboard of the bar, friction stalls the arm, and the gripper never reaches a graspable part of the handle.

Resolved: `rel_in_handle_frame` 'up' is eef − handle (positive when the hand is above), the opposite sign of obs[15]/[18] which the saved gate uses — so runs 84–86 selected the wrong states (hand 1–3.8 cm *below* the handle, i.e. fingers around the bar just before grasp); the saved edit is consistent with the notes (gate on for hundreds of steps in the failing target arms at obs_up ≈ −20 mm). Two new observations need checking: (1) in 5 target arms the gate is already on at t=0 (home pose 3.6–3.8 cm above the higher target handle, arm still) — I need the length of that initial burst and its effect on the first actions; (2) several target *successes* had long pre-grasp gate-on stretches (seed 30: 86/120 steps, seed 2: 36, seed 22: 45) — natural recoveries in the target geometry, so I can see how the hand actually got from the stall to a grasp (rise? slide direction?). I will redo the recovery analysis with the authoritative gate activations and the correct sign.

```python
def recovery_table(O, PH, garr0, garr1, seeds, succ):
    rows=[]
    for e in range(O.shape[0]):
        for r,garr in ((0,garr0),(1,garr1)):
            on_ = garr[e]>0
            gfirst = PH[e,:,2+r].argmax() if PH[e,:,2+r].any() else -1
            pre = on_.copy()
            if gfirst>=0: pre[gfirst:]=False
            if not pre.any(): continue
            ts_ = np.where(pre)[0]; t0 = int(ts_[0])
            # initial burst length (consecutive from t0)
            burst = 1
            while t0+burst<500 and pre[t0+burst]: burst+=1
            R = rel_traj(O,e,r); up = -R[:,2]   # obs convention (negative = hand above)
            tend = gfirst if gfirst>=0 else 499
            seg = R[t0:tend+1]
            rows.append((int(seeds[e]), r, t0, burst, int(pre.sum()), gfirst, *np.round(R[t0,:2]*1000,0), round(up[t0]*1000,0),
                         *np.round((R[tend,:2]-R[t0,:2])*1000,0), round((up[tend]-up[t0])*1000,0), round((up[t0:tend+1].max()-up[t0])*1000,1), int(succ[e])))
    return pd.DataFrame(rows, columns=['seed','arm','t0','burst','n_pre','grasp_t','out0','side0','up0','dout','dside','dup','maxrise','succ'])
print('TARGET'); print(recovery_table(O_tg, PH_tg, g0_tg, g1_tg, tg['seed'], succ_tg_).to_string())
g0_tr, g1_tr = gate_act(O_tr, Wcur)
dtr = recovery_table(O_tr, PH_tr, g0_tr, g1_tr, tr['seed'], succ_tr_)
print('TRAIN n=',len(dtr)); print(dtr.to_string())
```