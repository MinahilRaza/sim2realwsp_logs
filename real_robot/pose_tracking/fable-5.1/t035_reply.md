HYPOTHESIS: cause (1) is the velocity-feedback instability (fixable by low-passing/down-scaling the velocity readout); cause (2) is a systematic steady-state offset — the fingertip settles 3–5 cm above (err_z ≈ −0.04) and ~2 cm to the right of the goal, and for goal 0 also 5.6 cm short in x — consistent with a policy that learned to let the (now frozen) body pitch/lower for the final approach and whose arm-only error feedback is too weak to close the last centimetres

The final error vectors are systematic, not random: err_z ≈ −0.03…−0.05 m for all four target goals in both environments, err_y ≈ +0.02, plus err_x ≈ +0.056 for goal 0, and in training 33% of rollouts end with |e| > 0.04 m, so the policy routinely stops just inside the threshold. A targeted remedy is to increase the policy's position-error gain by scaling the err5 input columns of W0 (all 6 frames) by k > 1, so that the network's equilibrium is reached at a smaller true error; I test k = 1.25, 1.5, 2.0 on top of edit B in the surrogate for goal 0, goals 1–3 and training initial states (real plant and sim control), watching final distance, stability and approach overshoot. Confirmation: final distances shrink roughly in proportion to 1/k without new oscillation; refutation: no change in equilibrium error (the offset would then come from a different pathway) or instability.

```python
def scale_err5(W0base, k):
    W0n = W0base.copy()
    for kf in range(6): W0n[:, e5_cols[kf]] *= k
    return W0n
W0_B = edit_velocity_columns(1.0, average=True)
cands2 = {'B': with_W0(W0_B), 'B+e1.25': with_W0(scale_err5(W0_B,1.25)), 'B+e1.5': with_W0(scale_err5(W0_B,1.5)), 'B+e2.0': with_W0(scale_err5(W0_B,2.0))}
tg_idx2 = [0,4,1,2,3,5,6,7]   # goal 0 twice, goals 1-3
tr_idx2 = list(range(0,100,7))
for name, Wn in cands2.items():
    real=[]; sim=[]
    for e in tg_idx2:
        o0,q0,qd0,ri,gb = target_init(e); r = run_loop2(Wn, o0,q0,qd0,ri,gb, plant='real', latency=1)
        real.append((tg['goal_id'][e], r['success'], r['dist'][-50:].mean(), r['dist'].min(), r['spd'][-50:].max()))
    for e in tr_idx2:
        o0,q0,qd0,ri,gb = train_init(e); r = run_loop2(Wn, o0,q0,qd0,ri,gb, plant='sim')
        sim.append((r['success'], r['dist'][-50:].mean(), r['dist'].min(), r['spd'][-50:].max()))
    g0 = [x for x in real if x[0]==0]; g123=[x for x in real if x[0]!=0]
    print(f"{name:8s} REAL g0: final d {np.mean([x[2] for x in g0]):.3f} dmin {np.mean([x[3] for x in g0]):.3f} succ {sum(x[1] for x in g0)}/2 | g1-3: succ {sum(x[1] for x in g123)}/{len(g123)} final d {np.mean([x[2] for x in g123]):.3f} max spd {np.max([x[4] for x in g123]):.2f} "
          f"| SIM: succ {sum(x[0] for x in sim)}/{len(sim)} final d {np.mean([x[1] for x in sim]):.3f} dmin {np.mean([x[2] for x in sim]):.3f} max spd {np.max([x[3] for x in sim]):.2f}")
```