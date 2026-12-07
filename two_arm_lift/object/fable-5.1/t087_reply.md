HYPOTHESIS: The target pot body is ~1.2x larger (handles 2.8 cm higher, 1.4 cm further out); the policy's descent is feed-forward (ignores height inputs) so the fingertips land on top of the handle loop while still 4–9 cm inboard of the bar, friction stalls the arm, and the gripper never reaches a graspable part of the handle.

This table contradicts my notes: with the gate predicate as I just coded it (handle-frame 'up', |zdot| < 0.6 mm/step, pot_z < 0.92), the gate is never on in the failing target arms (seeds 0, 3, 4, 7, 8, 9, 10), whereas the notes say the saved gate covers 74–93% of stall states. Either my `rel_in_handle_frame` 'up' uses the opposite sign convention from obs[15]/[18] (which the saved weights use), or the failures' stall states lie outside this band. I will check the sign convention directly and recompute the gate from the actual saved network (gate unit activations G0/G1 via policy_forward on the recorded target observations), which is the authoritative test of what the submitted edit does.

```python
e=0
R0 = rel_traj(O_tg, e, 0)
print('corr R[:,2] vs obs15:', np.corrcoef(R0[:,2], O_tg[e,:,15])[0,1].round(3), ' sample', np.round(R0[::100,2],3), np.round(O_tg[e,::100,15],3))
Wcur = {n: load(n) for n in NAMES}
def gate_act(O, Wt):
    outl = policy_forward(Wt, O.reshape(-1,119))
    h1_ = outl[4].reshape(O.shape[0], O.shape[1], -1)
    return h1_[:,:,G0], h1_[:,:,G1]
g0_tg, g1_tg = gate_act(O_tg, Wcur)
rows=[]
for e in range(20):
    for r,garr in ((0,g0_tg),(1,g1_tg)):
        on_ = garr[e]>0.0
        gfirst = PH_tg[e,:,2+r].argmax() if PH_tg[e,:,2+r].any() else -1
        pre = on_.copy(); 
        if gfirst>=0: pre[gfirst:]=False
        t0 = int(np.where(pre)[0][0]) if pre.any() else -1
        up = O_tg[e,:,15 if r==0 else 18]
        rows.append((int(tg['seed'][e]), r, t0, int(pre.sum()), int(on_.sum()), gfirst, np.round(up[t0]*1000,0) if t0>=0 else np.nan, int(succ_tg_[e])))
print(pd.DataFrame(rows, columns=['seed','arm','t_on','n_pre','n_all','grasp_t','obs_up_mm','succ']).to_string())
```