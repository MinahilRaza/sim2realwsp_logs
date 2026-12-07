HYPOTHESIS: the target gripper's position target ramps ~3x more slowly, delaying finger closure and (via wind-up while the fingers are blocked) delaying release ~2-3x, while the policy's arm timing is configuration-driven, so grasps are missed/toppled and releases overshoot the compartment.

The residual decision changes of the compensated dilation are small and spread over phases (gripper flips 3.9% in approach where the command chatters anyway, 1.7% isolated steps in carry, which the wound-up gripper target makes physically inert), and the result is robust to the true slowdown ratio being 0.3–1.0. Now I choose s by estimating, from the training rollouts, three quantities for s ∈ {0.15,…,0.33}: (1) the fraction of grasps where the slow fingers would close before the dilated arm has moved 1.5 cm away, (2) the fraction of releases whose extrapolated landing point (training drift × 21/9 × release-speed ratio) stays inside the compartment, and (3) the fraction of episodes that would finish within 500 steps.

```python
def ratios_for(s):
    return {k: eff_ratio(s, v)[:6].mean() for k,v in seg.items()}
res=[]
for s in [0.15,0.2,0.25,0.3,0.33,1.0]:
    r = ratios_for(s)
    # (1) closing margin
    ok=0; n=0
    for e, cl, dg, t15, gqc, need, dz in rows:
        T_move = t15 / r['closing']
        T_fing = max(need,0) + 6
        ok += T_move > T_fing; n+=1
    frac_close = ok/n
    # (2) release landing
    inside=0; m=0
    for (e, op, nn, drift, gq), dvec in zip(rows2, dr):
        e=int(e); pl=int(op+nn)
        land = tr['obs'][e, pl+15 if pl+15<500 else -1, 7:9]  # carton after settling
        T_target = 3*(max(nn,3)-3) + 3
        scale = (T_target/max(nn,1)) * r['release'] if nn>0 else 1.0
        new_land = land + dvec*(scale-1)
        inside += (-0.095 < new_land[0] < 0.10) and (0.035 < new_land[1] < 0.28); m+=1
    frac_land = inside/m
    # (3) time budget
    rmean = np.mean([r['approach'], r['closing'], r['liftcarry'], r['release']])
    pt = tr['phase_first_step'][:,4]; pt=pt[pt>=0]
    frac_time = (pt/rmean + 20 < 500).mean()
    res.append((s, r['closing'], r['release'], rmean, frac_close, frac_land, frac_time))
    print(f's={s:.2f}: r_close={r["closing"]:.2f} r_rel={r["release"]:.2f} r_mean={rmean:.2f} | grasp-before-move {frac_close:.2f} | landing inside {frac_land:.2f} | within 500 steps {frac_time:.2f}')
```