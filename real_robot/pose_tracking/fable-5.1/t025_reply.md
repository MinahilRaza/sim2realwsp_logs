HYPOTHESIS: the SDK follower (0.2 s cubic toward the 0.2-s-ahead predicted reference, 10 Hz updates, ~0.02–0.04 s latency) adds phase lag and amplification at 4–5 Hz relative to the sim's stiff tracking, which pushes the policy's near-goal feedback loop past its stability margin into the 4.6 Hz limit cycle

The network evaluation matches the ONNX outputs to 1e-6 and the surrogate tracks the real rollout for ~0.5 s before diverging (expected for a chaotic closed loop), so I will use the surrogate as a qualitative stability test only. To design a fix grounded in the network, I now linearize the policy around the near-goal operating points of the real rollouts (finite-difference Jacobian of the 6 arm outputs w.r.t. all 240 inputs) and decompose the recorded oscillation of the actions (steps 150+) into contributions from the input groups (current/past joint positions, joint velocities, err5, tip_vel, action history). Confirmation: a few groups (e.g. joint-velocity/tip-velocity damping or the position/err stiffness in the newest frames) carry most of the oscillating action, which tells me which pathway to re-weight; the linear decomposition should reproduce the recorded action oscillation (R² high).

```python
def jacobian_fd(Wts, obs_pts, eps=1e-3):
    base = policy_forward(Wts, obs_pts.astype(np.float32))[-1][:, :6]
    Jm = np.zeros((240, 6))
    for i in range(240):
        p = obs_pts.copy(); p[:, i] += eps
        Jm[i] = ((policy_forward(Wts, p.astype(np.float32))[-1][:, :6] - base)/eps).mean(0)
    return Jm
# operating points: steps 150+ of oscillating target rollouts (subsample)
rng = np.random.default_rng(1)
pts = np.concatenate([tg['obs'][e,150:tg['length'][e]] for e in osc_rollouts]); pts = pts[rng.choice(len(pts), 400, replace=False)]
Jt = jacobian_fd(W, pts)
# group index sets
def idx(name): s=OBS_FIELDS[name]; return list(range(s.start, s.stop))
groups = {}
for k in range(6):
    groups[f'h{k}_q']  = idx(f'hist{k}_arm_q_rel'); groups[f'h{k}_qd'] = idx(f'hist{k}_arm_qd')
    groups[f'h{k}_err5'] = idx(f'hist{k}_err5'); groups[f'h{k}_tipv'] = idx(f'hist{k}_tip_vel'); groups[f'h{k}_tgt'] = idx(f'hist{k}_target_b')
for k in range(10): groups[f'act{k}'] = idx(f'act_hist{k}')
groups['base'] = list(range(0,12))
# decomposition of recorded action oscillation in r1 steps 150+
e=1; L=tg['length'][e]; o = tg['obs'][e,150:L]; a = tg['actions'][e,150:L,:6]
om = o.mean(0); da = a - a.mean(0)
contrib = {g: (o[:, ii]-om[ii]) @ Jt[ii] for g,ii in groups.items()}
total = sum(contrib.values())
print("linear reconstruction R2 of action oscillation per joint:", np.round(1-np.var(da-total,0)/np.var(da,0),2))
print("contribution std per group (joint el1=a3, wr0=a4, wr1=a5) and correlation with total")
rows=[]
for g,c in contrib.items():
    rows.append((g, c[:,3].std(), c[:,4].std(), c[:,5].std(), np.corrcoef(c[:,5], total[:,5])[0,1] if c[:,5].std()>1e-6 else 0))
rows.sort(key=lambda r: -r[3])
for r_ in rows[:22]: print(f"{r_[0]:8s} a3 {r_[1]:.3f} a4 {r_[2]:.3f} a5 {r_[3]:.3f}  corr_w_total(a5) {r_[4]:+.2f}")
# Aggregate by type
agg = {}
for typ in ['q','qd','err5','tipv','tgt']:
    agg[typ] = sum(contrib[f'h{k}_{typ}'] for k in range(6))
agg['act'] = sum(contrib[f'act{k}'] for k in range(10)); agg['base']=contrib['base']
print("\nAggregated by type: std of contribution to a5 and a3, and in-phase share (proj onto total)")
for typ,c in agg.items():
    share5 = np.dot(c[:,5], total[:,5])/np.dot(total[:,5], total[:,5]); share3 = np.dot(c[:,3], total[:,3])/np.dot(total[:,3], total[:,3])
    print(f"{typ:5s} a5 std {c[:,5].std():.3f} share {share5:+.2f} | a3 std {c[:,3].std():.3f} share {share3:+.2f}")
```