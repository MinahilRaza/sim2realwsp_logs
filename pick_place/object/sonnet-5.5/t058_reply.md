HYPOTHESIS: The target carton is about 3.8 cm shorter, so the policy's height-blind anticipatory close lands in the gable zone. A carton-top-referenced gate that holds the gripper open until the hand is 2 cm below the top, while the carton is in the start bin, fixes the cause.

The tipped-carton check found nothing that the gate could break. Every "tipped" success in training is a carton that tipped over after being dropped into the target compartment, where y > 0 already switches the gate off. No recorded episode ever recovered by grasping a tipped carton in the start bin.

I will now save G2 (s0 = −0.02, K = 8; layer-0 units 88 and 222 and layer-1 unit 82 repurposed) as the current edit. I will verify that the saved weights reproduce WG exactly, keep a copy in /work/best_1, and record the evidence in the notes. Before saving, these are the offline checks it must pass:
- no target or training pre-grasp close above s = −1.5 cm (target: 774 → 0),
- no gripper flips after placement (0–0.1%),
- held-phase gripper flips at about 1% (only grasps that formed inside the gable zone),
- arm collateral with a mean |Δa| of about 0.012–0.022 per phase.

```python
import shutil
for k_ in NAMES:
    save_edit(k_, WG[k_].astype(np.asarray(Worig[k_]).dtype))
Wsaved = current_weights()
print('max abs diff saved vs WG:', max(float(np.abs(np.asarray(Wsaved[k])-WG[k]).max()) for k in NAMES))
evaluate(Wsaved, 'SAVED G2 s0=-.02 K8')
os.makedirs('/work/best_1', exist_ok=True)
for f_ in os.listdir('/work/edited'): shutil.copy(os.path.join('/work/edited',f_), '/work/best_1/')
print(os.listdir('/work/best_1'))
with open('/work/notes.md','a') as f:
    f.write("""
## Key evidence (runs 45-57)
- s = ez - (2*mz - 0.80) = grip-site height above carton top (valid for any resting carton height). Train success by first-clamp s: (-.03,-.025] 98% (n40), (-.035,-.03] 90%, (-.025,-.02] 88%, (-.02,-.01] 53% (n15) -> gable zone = within ~2 cm of top, in BOTH envs.
- Target: all first clamps at s<=-0.019 succeed; s in [-0.013,+0.003] fail (seeds 1,15,25,35,37). Env-caused failures among seeds 0-40: 1,4,15,25,35,37 (all succeed in train). 5,24,39,40 fail in both.
- Close onset->clamp ~3-5 steps, hand sinks 0.4-1.2 cm meanwhile (2-3 mm/step) => release at s0=-0.02 predicts clamp ~-0.025..-0.032.
- With fingers open below s0 the policy commands close 60-90% (own behaviour); contact reflex g_pre up to 6.9.
- No recorded recovery grasp of a tipped carton in start bin (tipped successes are drops into target compartment, y>0 -> gate off).
## SAVED (run 58): G2 = build_gate2b(Worig, s0=-0.02, K=8): L0 u1=88 tanh(400*(s-s0)), L0 u2=222 tanh(50*carton_y), L1 v=82 = tanh(3*(u1-u2-1)), a7 += -4*(v+1).
  Means of 88,222 (L0) and 82 (L1) over all recorded obs folded into b1/b2. Copy in /work/best_1.
  Offline: target pre-grasp closes at s>-0.015: 774->0 (train 1543->346, all in 2 train eps where carton already pushed to y>0); post-place gripper flips 0-0.1%; held-phase flips 1.3%;
  arm collateral |da| mean 0.012-0.023 (p99 0.2-0.3), signed hand-offset bias <0.6 mm.
- Alternatives: WB contact latch: target gable-zone closes 774->466 (train 1543->575) => weaker. WP perception shift: ~no change. G1 (no y-condition): 48% gripper flips after placing => rejected.
""")
```