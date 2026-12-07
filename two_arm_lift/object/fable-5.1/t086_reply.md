HYPOTHESIS: The target pot body is ~1.2x larger (handles 2.8 cm higher, 1.4 cm further out); the policy's descent is feed-forward (ignores height inputs) so the fingertips land on top of the handle loop while still 4–9 cm inboard of the bar, friction stalls the arm, and the gripper never reaches a graspable part of the handle.

The grasp geometry in training is diverse: the wrist is yawed ~45° to the handle, finger gap at grasp onset is 2–6 cm, and grasps occur on the bar (out ≈ −5..−13 cm, |side| small, ~55%), at the corner (out ≈ 0, side ≈ 4–5 cm), or on a side post (out +2..+4.5 cm, side +4..+5.5 cm, ~24%) — any part of the loop counts. So in the target, a hand sliding outward on the loop top only needs to drop its fingers around any loop member. Now I compare the same quantities in the target: for each target arm, the first gate-on (stall) state, how many steps the gate would be on, whether/where it eventually grasped, and — for the 10 successes — whether their grasps came after a stall-like contact (natural recovery) or by direct descent. If target successes show "contact → small rise → slide → grasp", the float reproduces a path that works in the target geometry.

```python
rows=[]
for e in range(20):
    for r in (0,1):
        gon_, R, zd = gate_states(O_tg, e, r)
        gfirst = PH_tg[e,:,2+r].argmax() if PH_tg[e,:,2+r].any() else -1
        pre = gon_.copy()
        if gfirst>=0: pre[gfirst:] = False
        t0 = np.where(pre)[0][0] if pre.any() else -1
        n_on = int(pre.sum())
        st0 = np.round(R[t0]*1000,0) if t0>=0 else [np.nan]*3
        stg = np.round(R[gfirst]*1000,0) if gfirst>=0 else [np.nan]*3
        # natural recovery: rise between t0 and grasp
        rise = (R[t0:gfirst+1,2].max()-R[t0,2])*1000 if (t0>=0 and gfirst>t0) else np.nan
        rows.append((int(tg['seed'][e]), r, t0, n_on, int(gon_.sum()), gfirst, *st0, *stg, np.round(rise,1), int(PH_tg[e,:,4].any()), int(succ_tg_[e])))
dft = pd.DataFrame(rows, columns=['seed','arm','t_on','n_pre','n_all','grasp_t','out0','side0','up0','outg','sideg','upg','rise','lift','succ'])
print(dft.to_string())
```