HYPOTHESIS: The target cube is larger and much heavier. With the grasp mode on, its extra payload torque makes the arm sag, since the policy has only proportional height feedback. That leaves several target episodes near the 0.84 m threshold; ep2 fails separately from an approach collision.

The event timing from the last run is broken by the first steps of each episode. The cube is spawned above its rest height and drops during the first steps, so "lift-off" fired at t = 0. Unit 125 is also apparently briefly positive at episode start in many episodes, so "gate" fired at t = 0 too. The 3.7–4.1% "gate on while not holding" figure is likely inflated by those same initial steps. I will redo the timing with all event searches starting at t ≥ 20, after the cube has settled. I will also report the initial gate-on burst separately: how long it lasts and how large the feedforward is then. During those steps the arm is far from the cube, so a short burst would only nudge the start of the approach. The gate is safe if it turns on only around or after first finger contact, a few steps before real lift-off, and is rarely on without a held cube after t = 20.

```python
for env, D_ in [('train',tr),('target',tg)]:
    O = D_['obs']; h1o,_ = run(orig, O); g125 = h1o[:,:,125]
    gf = grasp_flag(D_); rest = O[:,20,2]
    rows_=[]; nohold=0; on_tot=0; init_len=[]
    for e in range(O.shape[0]):
        il = np.argmax(g125[e] <= 0) if (g125[e,0] > 0) else 0
        init_len.append(il)
        con = np.where(gf[e,20:] > 0.5)[0]; t_con = con[0]+20 if len(con) else -1
        gate = np.where(g125[e,20:] > 0)[0]; t_gate = gate[0]+20 if len(gate) else -1
        up = np.where(O[e,20:,2] > rest[e]+0.005)[0]; t_up = up[0]+20 if len(up) else -1
        rows_.append((t_con, t_gate, t_up))
        on = (g125[e] > 0); on[:20] = False
        nh = on & (O[e,:,2] < rest[e]+0.002) & ~(gf[e] > 0.5)
        nohold += nh.sum(); on_tot += on.sum()
    rows_ = np.array(rows_); ok = (rows_>=0).all(1)
    print(env, 'eps with events', ok.sum(), '/', len(rows_), '| initial gate-on burst length (steps) pct 50/90/max', np.percentile(init_len,[50,90,100]))
    print('  gate - first contact: pct 0/10/50/90/100', np.percentile(rows_[ok,1]-rows_[ok,0],[0,10,50,90,100]))
    print('  liftoff - gate      : pct 0/10/50/90/100', np.percentile(rows_[ok,2]-rows_[ok,1],[0,10,50,90,100]))
    print('  gate-on (t>=20) with cube on table & no contact: %d of %d (%.2f%%)' % (nohold, on_tot, 100*nohold/on_tot))
    if env=='target': print('  per ep (contact, gate, liftoff):', rows_.tolist())
```