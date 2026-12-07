HYPOTHESIS: The target pot is ~20% larger and heavier (bar/rim/wall 2.8 cm higher, 1.4 cm further out relative to the robots). The policy's approach follows a learned descend-and-retract path in its proprioceptive frame from a start that is now 2.8 cm too low and 1.4 cm too far relative to the bar. Its feedforward descent therefore reaches rim/bar-top level (pads ~1 cm below the grip site) before the fingers straddle the bar, and it wedges; separately, the hold set-point leaves the bottom marginal.

Run 68 shows the combination works in the surrogate: the perceived translation plus a clearance term (hold the grip site ≥ ~3.5 cm above the bar while it is >2.5 cm short of alignment and the gripper is open). Target crossings rise to −1.4/−1.5 cm with ok-shares 0.78/0.70 (original 0.11/0.23), the grasp pose is still reached (60/50%, as in training) at t≈32-38, and training stays fine (0.88/0.84). The clearance term is a new gated behaviour (fallback category), so it must be built from signals the network can compute.
- The height deficit is linear in g2h_z.
- The "short of alignment along the out axis" gate is bilinear in inputs (g2h · pot-handle direction), so I need an existing hidden unit that already encodes it, or a cheap construction.

I will therefore scan both hidden layers on approach states for (a) units that track rel_out and rel_up per robot, (b) dead or near-constant units that could be repurposed losslessly (by absorbing their constant output into the next layer's bias), and (c) whether low starts in training also predict wedges (evidence for the mechanism).

```python
ma = np.zeros((100, 60), bool); ma[:] = True
Oap = np.concatenate([Otr[:, :60].reshape(-1,119), Otg[:, :60].reshape(-1,119)])
gopen = np.minimum(Oap[:, sl('robot0_gripper_qpos')][:,0], Oap[:, sl('robot1_gripper_qpos')][:,0]) > 0.025
Oap = Oap[gopen]
x, pre0, h0, pre1, h1, out = [np.asarray(v) for v in policy_forward(Wo, Oap)]
for r in (0,1):
    R = potframe(Oap, r)
    for lname, H in [('h0', h0), ('h1', h1)]:
        for ci, cn in [(0, 'rel_out'), (2, 'rel_up')]:
            c = np.array([np.corrcoef(H[:, k], R[:, ci])[0,1] if H[:, k].std() > 1e-4 else 0 for k in range(256)])
            top = np.argsort(-np.abs(c))[:4]
            print(f"r{r} {lname} best |corr| with {cn}: {[(int(k), round(c[k],3)) for k in top]}")
# dead / constant units over ALL data
Oall = np.concatenate([Otr.reshape(-1,119)[::7], Otg.reshape(-1,119)[::3]])
_, _, H0a, _, H1a, _ = [np.asarray(v) for v in policy_forward(Wo, Oall)]
s0 = H0a.std(0); s1 = H1a.std(0)
print("h0 units with std<0.02:", np.where(s0 < 0.02)[0].tolist(), " min std", s0.min().round(4))
print("h1 units with std<0.02:", np.where(s1 < 0.02)[0].tolist(), " min std", s1.min().round(4))
print("h0 lowest-std units", [(int(k), round(s0[k],4), round(H0a[:,k].mean(),3)) for k in np.argsort(s0)[:6]])
print("h1 lowest-std units", [(int(k), round(s1[k],4), round(H1a[:,k].mean(),3)) for k in np.argsort(s1)[:6]])
# low start vs wedge in training
R0 = potframe(Otr, 0); jr = jam_region(R0[:, :200]); dwell = np.array([np.max(np.convolve(jr[e].astype(float), np.ones(10), 'valid')) >= 10 for e in range(100)])
print("TRAIN r0 start rel_up (cm): wedge eps mean", (R0[dwell,0,2]*100).mean().round(2), " others", (R0[~dwell,0,2]*100).mean().round(2), " start rel_out wedge/others", (R0[dwell,0,0]*100).mean().round(2), (R0[~dwell,0,0]*100).mean().round(2))
```