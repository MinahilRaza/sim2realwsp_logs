HYPOTHESIS: The target carton is about 3.8 cm shorter (resting centre 0.862 instead of 0.881 m, top about 0.924 instead of 0.962 m). The policy has no carton-height pathway, so its anticipatory gripper close fires at the training hand height. In the target that height is within 2 cm of the carton top, where the fingers pinch the gable or slip.

The chatter split shows that the steady open-finger approach the gate produces is ordinary for this policy. Training episodes with the least approach chatter succeed 84%, against 84–88% for the others (25 episodes each). They grasp a little later (median step 84 against 61–74), which is well within the 500-step budget.

The sanity check also behaves as expected. Where the recorded fingers were already steady and open, forcing them open changes the intended motion by only 0.7 mm rms. So the 12–24 mm differences come entirely from removing chatter-induced finger-velocity signals, the policy's contact sense.

The analysis is complete and the saved edit (G2) is final. I will record runs 59–70 in the notes so the evidence for the submitted edit and the rejected alternatives is kept, and confirm one last time that /work/edited matches the backup in /work/best_1.

```python
with open('/work/notes.md','a') as f:
    f.write("""
## Validation of saved G2 (runs 59-70)
- Seed-15 early close at s=-0.6cm was a finger BUMP (joint_vel/acc + asymmetric gripper qvel drive the stop+lift+close; swap test). Chatter narrows fw to ~0.062 < carton diagonal 0.071 while fingers are already beside the short carton. Gate holds fw=0.08 during approach -> fewer bumps.
- Continued-descent probe (hand lowered by IK, fingers open): G2 closes in 100% train / 100% target (seed 5 needs >6.5 cm), at s median -0.025 / -0.024, never in gable zone. WB contact latch: closes only 47%/30% during free descent, 4%/15% in gable zone. Original onset in gable zone 44% train / 70% target.
- s0 sensitivity: s0=-0.015 -> close s -0.017..-0.031; s0=-0.025 -> -0.026..-0.031. Chosen -0.02 between gable boundary (fail >= -0.013) and palm stop.
- Collateral of folded units: arm |da| 0.012-0.023 vs policy's own step-to-step |da| 0.94 (~2%). Units (137,229) no better.
- Steady-open approach (gate side-effect): rms intended dp change 12.5 mm train / 23.7 target, all from chatter states (steady-open states: 0.7 mm). Training episodes with least chatter succeed 84% vs 84-88% others -> benign.
- 'Settled' probe (zero joint vel): policy always rises (learned stop=>lift cue), identical for original -> stalls above s0 would give rise & retry, not deadlock.
## FINAL: G2 saved (runs 52 build_gate2b, 58 save). Predicted target ~85-90% (from ~76%), train ~85-90% (gable-zone train failures also addressed).
""")
same = all(np.array_equal(np.load(f'/work/edited/{k}.npy'), np.load(f'/work/best_1/{k}.npy')) for k in NAMES)
print('edited == best_1:', same, '| edited tensors:', edited())
```