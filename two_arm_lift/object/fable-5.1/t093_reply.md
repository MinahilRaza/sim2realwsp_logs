HYPOTHESIS: The target pot body is ~1.2x larger (handles 2.8 cm higher, 1.4 cm further out); the policy's feed-forward descent brings the fingertips onto the top of the handle loop in a configuration where the quasi-static push it exerts is too vertical to overcome friction, so the hand sticks instead of sliding onto the bar as it does in training.

The displacement decomposition shows the hand itself moves in training recoveries (−20…−48 mm toward the bar, −15…−30 mm down, pot moves <1 cm), while in target failures the hand does not move at all for 60+ steps despite similar intended Cartesian motion directions. For sliding, what matters is not the intended motion J·dq but the quasi-static contact force F solving Jᵀ F = τ = kp·0.05·a (per-joint clipped command): its tangential/normal ratio must exceed the friction coefficient. I will compute that force direction in the handle frame at the stall onsets (training recoveries vs target recoveries vs target failures) and over the stall periods. If target failures have a markedly lower tangential/normal ratio (< ~1) than training recoveries, friction-stick is confirmed mechanistically and the float (reducing the normal force by lifting) is the right lever; if the ratios are similar, the block is geometric.

```python
def contact_force_dir(o, a, r):
    q = o[19:26] if r==0 else o[69:76]; Bp, yw = BASE[r]
    J = jac(q, Bp, yw)                       # 3x7
    dq = 0.05*np.clip(a[0:7] if r==0 else a[8:15], -1, 1)
    tau = 50.0*dq                            # kp=50
    Fw = np.linalg.pinv(J.T)@tau             # 3 world force (N) that these torques would exert at the eef
    Hf = handle_frame(o, r); Fh = Hf@Fw
    return Fh
rows=[]
for df_,O,A,lab in ((dtg,O_tg,A_tg_,'tg'),(dtr,O_tr,A_tr_,'tr')):
    seeds_arr = (tg if lab=='tg' else tr)['seed']
    for _,rw in df_.iterrows():
        e = int(np.where(seeds_arr==rw.seed)[0][0]); r=int(rw.arm); t0=int(rw.t0)
        if t0==0: continue
        kind = 'fail' if rw.grasp_t<0 else ('late' if rw.n_pre>50 else 'recov')
        # average over the first min(burst,10) stall steps
        tb = int(min(rw.burst,10)); Fs = np.array([contact_force_dir(O[e,t],A[e,t],r) for t in range(t0,t0+tb)])
        Fm = Fs.mean(0); tang = np.hypot(Fm[0],Fm[1]); ratio = tang/max(-Fm[2],1e-6)
        rows.append([lab, rw.seed, r, t0, kind, *np.round(Fm,1), round(tang,1), round(ratio,2)])
dF = pd.DataFrame(rows, columns=['env','seed','arm','t0','kind','F_in','F_al','F_up','F_tan','tan/normal'])
print(dF.to_string())
print(dF.groupby(['env','kind'])[['F_in','F_al','F_up','F_tan','tan/normal']].median().round(2))
```