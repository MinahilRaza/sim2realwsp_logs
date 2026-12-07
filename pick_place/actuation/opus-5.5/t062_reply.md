HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo that responds about half as strongly per step (steady-state speed ~0.72×). This miscalibrates the policy's joint_vel readings (its "still travelling → keep the gripper open" cue and arm damping), and with the delay its tentative closing pulses become near-full closes. Narrow fingers then meet the carton top (topples in eps 2, 10, 16) or the side (ep 1). Further losses come from a weak pinch drop (ep 18), a brief lost grasp (ep 9) and a mistimed carry release (ep 13).

Opening when the hand first descends past the carton top predicts outcome only weakly. In target, narrow (<50 mm) crossings succeed in 44% and topple in 33%, versus 64% and 9% for wide ones; train shows the same direction. So pre-grasp narrowing matters but is one of several target-specific failure routes, and the probe's narrowing counts will overstate the success gain of any fix. Before testing further candidates I will write the findings so far into notes.md, since the earlier notes lacked the candidate definitions. I will also run the open-loop phase check for the second gripper-side candidate (vel ×1.4 + finger-position predictor τ = 0.1 s) against vel ×1.4 alone. The predictor is only acceptable if it adds no "→ open" flips during grasp-before-lift and held-carry segments, because a delay-compensated finger reading could otherwise trigger reopening during a real grasp.

```python
notes_add = r'''
## Session 2 findings (runs 41-61)
- Kernel candidates: make_edit(scale_in={field: s}) rescales raw input o'=s*o via W0 cols + b0 (o'=s*o; x'=s*x+(s-1)mu/sd). 
- Per-joint fitted step maps: per-step action gain ratio tg/tr 0.45-0.55 (all joints), steady-state vel per sustained action ratio 0.69-0.74,
  empirical |vel| while saturated ratio ~0.7. Uniform across joints -> global joint_vel scale is physically justified, 1.4 (steady) .. 1.9 (per-step).
- Arm actions are SATURATED during approach (joints 1,3,5,6: 80-100% |a|>0.98) -> output-gain fix (B: joint rows x2) cannot speed approach; probe: B worse (12/20 narrow vs 9).
- Closing onset at similar rel z (9.4 tg vs 9.2 tr cm) but descent 3x slower (-0.054 vs -0.158 cm/step); fingers 75->55mm in 3 steps tg vs 11 tr; relz at 55mm 9.0 vs 5.6 cm.
- Delay mechanism: policy reverses a closing pulse after seeing finger motion (brake: a7 -0.35 per -10mm opening, -0.39 for closing finger vel); with 2-step delay pulse costs ~40-50mm (sign-integrator ~10mm target/step).
- a7 bias shift (-0.2,-0.4) and gripper_qvel gain (x2,x3) do NOT help in probe; joint_acc scaling alone hurts.
- Probe (arrival, target plant, 100 init states: 20 rec + 80 train-only kin maps): narrow(<55mm) arrivals orig 57, vel1.4 27, vel1.6 21, vel1.9 16;
  lateral>3cm at arrival orig 55, vel1.4 28, vel1.6 43, vel1.9 69. vel1.4+qpos-predictor(tau 0.1s) 24 narrow, min10<50 26 (vs 39).
- Train plant: vel>=1.7 breaks arrival in probe (9-13/20 arrive); vel1.4 ok (18-19/20).
- Target-specific failures: eps 2,10,16 pre-grasp topple (narrow pulses above carton), 1 lateral offset + pulses, 9 grasp lost pre-lift, 18 pinch drop during lift, 13 carry release at x=0.158 (train 0.108; hand x path lags).
- Opening at crossing of carton top predicts outcome only weakly (target narrow<50: succ .44 topple .33 vs wide .64/.09).
- Open-loop phase effect of vel scaling: flips mainly close->open in approach; grasp-nolift ~1% flips; carry only open->close (delays release, ok).
'''
with open('/work/notes.md', 'a') as f_: f_.write(notes_add)
QP = add_qpos_predictor(V14, 0.1)
for nm_, Wd_ in [('vel1.4', V14), ('vel1.4+qpospred0.1', QP)]:
    print('===', nm_, 'TARGET'); [print('  ', r_) for r_ in phase_change(Wd_, obs_tg, Lg)]
    print('===', nm_, 'TRAIN'); [print('  ', r_) for r_ in phase_change(Wd_, obs_tr, Lr)]
```