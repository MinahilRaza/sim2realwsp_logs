HYPOTHESIS: Robot0's joint controller is underdamped in the target (kp = 50, ζ ≈ 0.5). This causes (1) a too-fast, overshooting reach, driven mainly by joint 1's saturated command, and (2) persistent jitter of robot0 near the handle and during the grasp. In target episode 15, robot0 hovers 7–10 cm from its handle with joint-speed norm 0.15–0.27 for the entire episode, against about 0.03 in a training hold. That jitter keeps it from ever grasping.

The two failure timelines differ. In episode 15, robot0 never settles onto its handle: it keeps oscillating, while robot1 alone drags the pot up to about 15 cm. In episode 18, both arms grasp and hold the pot from step 70 to 310 with a 15–18° tilt (training holds are typically 2–12°), then robot1 loses its grip and the pot falls. So the damping deficit matters beyond the reach as well, in the unsaturated hover and grasp regime, where an output-side velocity term is effective. The network has no linear velocity-to-action pathway, so adding one needs hidden units. Since no unit is constant, I'll check whether some units are nearly redundant: pairs whose outputs are almost perfectly correlated over all 60,000 recorded states. One unit of such a pair can be merged into its partner by moment matching (same mean and std), which preserves the network's function and frees the other unit for a damping relay. If at least 7 pairs per layer have |corr| above about 0.97, a near-lossless output-damping fix is feasible. Otherwise I'll measure the cost of the least-important units instead.

```python
C0=np.corrcoef(h0.T); C1=np.corrcoef(h1.T)
for nm,C in [('layer0',C0),('layer1',C1)]:
    A=np.abs(C.copy()); np.fill_diagonal(A,0)
    best=A.max(1); order=np.argsort(-best)
    print(nm,'units with highest max|corr| to another unit:')
    print('  ', [(int(u),int(A[u].argmax()),round(float(best[u]),3)) for u in order[:16]])
    print('   count |corr|>0.99: %d, >0.97: %d, >0.95: %d'%((best>0.99).sum(),(best>0.97).sum(),(best>0.95).sum()))
```