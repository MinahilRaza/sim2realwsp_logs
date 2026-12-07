HYPOTHESIS: robot0's joint controller is underdamped in the target (ζ≈0.6 vs ≈1.1, kp unchanged; robot1 unchanged); due to per-step target re-anchoring the arm responds ~1.7–1.8× more strongly per unit command and carries momentum, so robot0 overshoots and knocks/tilts the pot.

Freeing the 14 units leaves hold-phase biases ≤0.03 on every action (full edit ≤0.07, on robot0's wrist-rotation joint which bears no load), so no load-bearing command is systematically shifted; the small negative hold-phase means on robot0 come from the damping resisting the slow drift of the arm, which is benign or helpful. As a last collateral check I quantify the worst-case changes to robot1's and the grippers' actions over all recorded states (99th percentile and max of |Δa|), and I summarise which weight entries were changed per tensor for the record; then I'll do a final review of the alternative-fix comparison numbers in the notes.

```python
Xall_ = normalize(np.concatenate([tr['obs'].reshape(-1,119), tg['obs'].reshape(-1,119)]))
dA_all = actions_from(Wcur, Xall_) - actions_from(W, Xall_)
print("robot1 rows: 99th pct |da| per action", np.quantile(np.abs(dA_all[:,8:16]),0.99,axis=0).round(3), " max", np.abs(dA_all[:,8:16]).max(0).round(2))
print("gripper0: 99th pct", np.quantile(np.abs(dA_all[:,7]),0.99).round(3), " max", np.abs(dA_all[:,7]).max().round(2))
print("robot0 joints: 99th pct", np.quantile(np.abs(dA_all[:,:7]),0.99,axis=0).round(2))
for k in NAMES:
    diff = Wcur[k]!=load_original(k); print(f"{k}: {diff.sum()} entries changed of {diff.size}")
# record of edit parameters
print("freed layer0 units:", list(free0), " freed layer1 units:", list(free1), " alpha", alpha_final, " c", c_final)
print("W0 new rows (nonzero cols):", [(int(k), int(np.nonzero(Wcur['W0'][k])[0][0]), round(float(Wcur['W0'][k].max()),4), round(float(Wcur['b0'][k]),4)) for k in free0])
print("W2 new cols:", [(int(m), int(np.nonzero(Wcur['W2'][:,m])[0][0]), round(float(Wcur['W2'][:,m].sum()),3)) for m in free1])
```