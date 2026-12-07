HYPOTHESIS: The target carton is ~3.7 cm shorter; the policy closes the gripper on its plunge trigger regardless of the hand's gripper-frame height above the carton, so on the shorter carton the fingers close at its top edge; a veto on starting to close while rel z > 4.0 cm (released once the fingers begin closing) makes contact land at ~2.5-3.7 cm in both environments.

With α = 100, C = 10, k = 2.5 the comparator switches between rel z 0.039 and 0.041 (fingers open), the threshold moves to 0.045 when the fingers read 0.038 and vanishes once they have closed by ≥ 1 cm; on recorded target plunges with fingers held open the edited policy commands the close at rel z 0.035-0.039 (the depth of every successful target grasp) wherever the recorded hand went that low, and leaves holds (0.092 vs 0.093 open fraction) and joint commands (≤ 0.2 mm/step motion change) essentially unchanged. The unit-replacement costs of the candidate h0 units are all physically negligible, so I keep unit 170 (validated in all checks). I now save this edit (fix A: a gated height comparator written into one h0 and one h1 unit — an override-type edit, justified because the policy has no usable height dependence to rescale), verify the saved tensors reproduce the checked actions, write notes, and back up to /work/best_1.

```python
import shutil
for k in NAMES: save_edit(k, WA4[k])
print('edited tensors:', edited())
Wc = current_weights()
print('saved == built:', all(np.allclose(Wc[k], WA4[k]) for k in NAMES))
print('max |delta action| on all recorded obs (saved):', np.abs(policy_act(Wc, Oall) - a_base).max(0).round(3))
os.makedirs('/work/best_1', exist_ok=True)
for f in os.listdir('/work/edited'): shutil.copy(os.path.join('/work/edited', f), '/work/best_1/')
notes = """# Notes (WSP milk-carton policy repair)

## Diagnosis
- Target env: carton rests with centre z=0.8624 vs 0.8809 in training (step-0 milk z 0.8595 vs 0.885); width unchanged
  (finger qpos at grasp ~0.02/-0.025 both; fallen-over z 0.8379 both). => carton ~3.7 cm SHORTER (top 0.0624 vs 0.0809 above centre).
- Policy = velocity-state machine: joint vels saturate at +-0.16 rad/s (impedance ctrl steady state for |a|=1), act as memory.
  Approach descends open-loop (~0.75 mm/step: j2,j4,j6 saturated +1). Close + plunge triggered by horizontal alignment
  (joint_vel/rel-xy ramp), at the SAME step and SAME hand height (eef z ~0.944) in train and target (matched seeds).
- Fingers (fixed speed ~2.7 mm/step) touch after hand sinks ~0.9 cm (rel z): train contact at rel z ~0.048 (gripper-frame),
  target same => only ~1 cm below the shorter top => edge grasp slips / knocks carton (failures: no grasp or grasp at rel z>=0.047).
  Successful target grasps: rel z at contact 0.023-0.036. Failures 0.05, 0.054.
- No height servo: perceiving hand higher (joint shifts) or carton lower (milk z / rel z shifts) gives incoherent/weak action changes;
  rel z -> grip pathway ~14x too weak (+10 cm rel z shift only halves close rate, and slows plunge). Plunge already max-speed pure-vertical.
- Fix B (global grip bias -1.5): erratic delays, opens gripper on 25% of hold steps -> rejected.

## Fix A (saved, /work/edited and /work/best_1): gated height comparator veto on gripper close
- h0 unit 170 -> tanh(100*[(relz - 0.040 - 2.5*(0.040 - qavg))/std2]) (relz = obs[2] gripper-frame carton z; qavg=(q60-q61)/2 finger opening).
  Old role of unit removed (its mean moved into b1). h1 unit 137 -> tanh(2*(h0_170+1)) in {0, ~1}; old role removed (mean into b2).
  W2[7,137] = -10: gripper cannot start closing while hand > 4.0 cm above carton centre (fingers open). Once fingers close >=1cm, veto off.
- Checks: joint actions change <=0.22 (motion <=0.8 mm/step, mean 0.06 mm/step); holds unchanged (open frac 0.092 vs 0.093);
  release only reinforced (99% open after release vs 62%); recorded target plunges with fingers open -> close at rel z 0.035-0.039
  (1.6-3.9 cm below shorter top). Training: close delayed median 7 steps -> grasps ~1 cm deeper (within training range 0.024-0.066).
- Params: alpha=100, beta=2, C=10, thr=0.040, k=2.5, u0=170, v1=137 (code run 33/34).
"""
open('/work/notes.md','w').write(notes); print('notes written')
```