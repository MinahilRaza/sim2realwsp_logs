HYPOTHESIS: The target cube is larger and much heavier. With the grasp mode on, its extra payload torque makes the arm sag, since the policy has only proportional height feedback. That leaves several target episodes near the 0.84 m threshold. ep2 fails for a separate reason (approach collision).

The time courses show the deficit is mainly arm sag, not slip. Target eef height in carry is 0.6–1.1 cm below the training twin in eps 1, 4 and 10, and about 1.8 cm in ep15. Cube-in-gripper slip is only slightly larger: ep1 −3.5 mm vs −2 mm over 350 steps, ep10 about the same. (The automatic slip table is invalid: the cube spawns above 0.83 m, so "lift-off" was detected at t=0. I am ignoring it.) So raising the carry level is the right lever. But the edit's feedforward (gated by h1 unit 125) must not act when the cube is not actually held: a mistimed upward push could pull the fingers off a half-closed grasp, or lift an empty gripper during a regrasp. I will check this on all recorded data. For each step I reconstruct the both-pads-touching flag from the reward (grasp = 2.25·r − reach). Then I ask:
1. When does unit 125 cross 0, relative to first finger contact and to real lift-off (cube z > rest + 5 mm)?
2. How much time is unit 125 on while there is no contact and the cube is on the table?

If the gate comes on only after contact, and almost never without a held cube, the gated feedforward is safe in both environments.

```python
def grasp_flag(D_):
    O = D_['obs']; r_ = D_['rewards']
    dnext = np.linalg.norm(np.concatenate([O[:,1:,7:10], O[:,-1:,7:10]],1), axis=2)
    g_ = (r_*2.25 - (1-np.tanh(10*dnext)))/0.25
    g_ = np.where(r_>=0.999, np.nan, g_)   # lifted -> reward saturates, flag unknown
    return g_
for env, D_ in [('train',tr),('target',tg)]:
    O = D_['obs']; h1o,_ = run(orig, O); g125 = h1o[:,:,125]
    gf = grasp_flag(D_)
    rest = O[:,20,2]
    rows_=[]; off_nohold=0; on_tot=0
    for e in range(O.shape[0]):
        con = np.where(gf[e] > 0.5)[0]; t_con = con[0] if len(con) else -1
        gate = np.where(g125[e] > 0)[0]; t_gate = gate[0] if len(gate) else -1
        up = np.where(O[e,:,2] > rest[e]+0.005)[0]; t_up = up[0] if len(up) else -1
        rows_.append((t_con, t_gate, t_up))
        on = g125[e] > 0
        nohold = on & (O[e,:,2] < rest[e]+0.002) & ~(gf[e] > 0.5)
        off_nohold += nohold.sum(); on_tot += on.sum()
    rows_ = np.array(rows_)
    ok = (rows_>=0).all(1)
    print(env, 'eps with all events', ok.sum(), '/', len(rows_))
    print('  gate - first contact (steps): pct 0/10/50/90', np.percentile(rows_[ok,1]-rows_[ok,0],[0,10,50,90]))
    print('  liftoff - gate (steps): pct 0/10/50/90', np.percentile(rows_[ok,2]-rows_[ok,1],[0,10,50,90]))
    print('  gate-on steps with cube on table & no contact: %d of %d (%.2f%%)' % (off_nohold, on_tot, 100*off_nohold/on_tot))
    if env=='target': print('  per ep (contact, gate, liftoff):', rows_.tolist())
```