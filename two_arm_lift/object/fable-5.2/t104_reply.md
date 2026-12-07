HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m, handles 2.8 cm higher and 1.4 cm further out), so the policy's fixed-timing shoulder descent lands the open gripper on the rim/bar top before it is horizontally aligned (stall), and its absolute hold height leaves the taller pot's bottom too close to the 10 cm threshold; a residual weak bin (robot1, yaw ≥ 40°) comes from the wider body under its outer finger.

The helpers are sufficient to generate new starts. The recorded initial states confirm the layout: pot centre uniform within ±0.03 m at z = 0.87, quaternion (0, 0, sin(ψ/2), cos(ψ/2)) with ψ = 180° + yaw, handles at (0, ±0.155, 0.06) in the pot frame, joint velocities zero and fingers at ±0.0208. I will build fresh starts by drawing new pot positions and yaws and pairing them with arm states recombined from the recorded episodes (robot0 from one episode, robot1 from another), optionally with the arm noise scaled up. First I verify the generator by reproducing the 100 recorded training starts from their own pot poses. Then I score original, `best_1` and `best_2` on 600 fresh starts at the target size and the training size, and on a wider set (pot ±0.045 m, yaw ±75°, arm noise ×1.5). With n = 600 the standard error is about 2 points, enough to tell whether the two candidates really differ and whether the 100-start numbers hold up out of sample.

```python
import numpy as np
home_r = {r: init_R[:, OBS_FIELDS[f'robot{r}_joint_pos']].astype(float).mean(0) for r in (0, 1)}
def fresh_states(N, seed, xy=0.03, yawmax=60.0, arm_scale=1.0, db=0.014, pot_from=None):
    rng_ = np.random.default_rng(seed)
    if pot_from is None:
        i0_ = rng_.integers(0, 100, N); i1_ = rng_.integers(0, 100, N)
        px = rng_.uniform(-xy, xy, N); py = rng_.uniform(-xy, xy, N); yaw_ = rng_.uniform(-yawmax, yawmax, N)
    else:
        i0_ = np.arange(100); i1_ = np.arange(100); px = pot_from[:, 0].astype(float); py = pot_from[:, 1].astype(float); yaw_ = yy.copy()
    o = init_R[i0_].astype(float).copy(); o[:, 69:119] = init_R[i1_][:, 69:119]
    if arm_scale != 1.0:
        for r in (0, 1):
            q_ = o[:, OBS_FIELDS[f'robot{r}_joint_pos']]; qn_ = home_r[r] + arm_scale * (q_ - home_r[r])
            rebuild_robot_fields(o, r, qn_, o[:, OBS_FIELDS[f'robot{r}_eef_quat']].copy())
    psi = np.radians(180.0 + yaw_)
    o[:, 0] = px; o[:, 1] = py; o[:, 2] = 0.87
    o[:, 3] = 0.0; o[:, 4] = 0.0; o[:, 5] = np.sin(psi / 2); o[:, 6] = np.cos(psi / 2)
    o = target_init_from_train(o, db=db)
    return o, yaw_
# generator check: reproduce the recorded training starts
o_chk_, _ = fresh_states(100, 0, db=0.0, pot_from=init_R)
print('generator check vs recorded training starts: max |diff| =', float(np.abs(o_chk_ - init_R).max()), '| worst fields:', [(int(i_), float(np.round(np.abs(o_chk_ - init_R).max(0)[i_], 5))) for i_ in np.argsort(-np.abs(o_chk_ - init_R).max(0))[:4]])
def eval_states(Wx, o_init, b_, n_steps=300):
    fnx = lambda o: policy_act(Wx, o.astype(np.float32))
    P_, _ = free_rollout_freeze(fnx, o_init, n_steps, b_, freeze=True)
    tds = [touchdown(P_, r, b_) for r in (0, 1)]
    return [(td['t'] >= 0) & (td['sd'] > 0.004) for td in tds], [np.mean(td['t'] < 0) for td in tds]
FRESH = {}
conds = [('nominal ranges, TARGET pot', dict(db=0.014), 600, 11), ('nominal ranges, TRAIN pot', dict(db=0.0), 600, 11),
         ('wide (xy 0.045, yaw 75, arm x1.5), TARGET pot', dict(db=0.014, xy=0.045, yawmax=75.0, arm_scale=1.5), 600, 12)]
for lab_, kw_, N_, sd_ in conds:
    o_f, yaw_f = fresh_states(N_, sd_, **kw_)
    b_ = 0.07 + kw_['db']
    print(f'--- {lab_} (n={N_})')
    for nm_, Wx_ in [('orig', W_orig), ('best_1', W_final1), ('best_2', W_final2)]:
        cl_, nd_ = eval_states(Wx_, o_f, b_)
        FRESH[(lab_, nm_)] = (cl_, yaw_f)
        edges = [-76, -40, -20, 0, 20, 40, 76]
        byy = ' '.join('%.2f/%.2f' % (cl_[0][(yaw_f >= a_) & (yaw_f < b2_)].mean(), cl_[1][(yaw_f >= a_) & (yaw_f < b2_)].mean()) for a_, b2_ in zip(edges[:-1], edges[1:]))
        print(f'   {nm_:7s} clean r0 {cl_[0].mean():.3f} r1 {cl_[1].mean():.3f} both {(cl_[0] & cl_[1]).mean():.3f} | not down {nd_[0]:.3f}/{nd_[1]:.3f} | by yaw (<-40,-40..-20,-20..0,0..20,20..40,>40) r0/r1: {byy}')
```