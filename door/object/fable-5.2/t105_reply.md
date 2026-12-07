HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (its tip ends about 20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its hand at the handle site, never gets a finger behind the lever, only presses the tip, slips off at 0.75-1.08 rad and the latch never releases.

Run 104 clears the last geometric concern. When the fingers start to overlap the lever, the finger gap is about 63 mm (39-78 mm), not the 35 mm it has at the crossing. The outer finger keeps 14-38 mm in front of the lever in training and a predicted 10.6-42 mm under V10, so the edit's 3.5 mm offset toward the door cannot make it strike the lever's end face. For the door-side finger the offset actually helps: its predicted clearance behind the lever's back face is +5.7 mm on average with 13% of episodes below zero, against -0.6 mm and 52% in training, where the finger evidently slides around the tip corner in light contact.

All the checks I set out are now done and none argues against the saved edit, so I will stop analysing. This run records the final checks (runs 102-104) in the notes, verifies once more that `/work/edited` equals `/work/best_2` and reproduces the in-memory V10 weights, and prints the constants I need for the write-up. If that verification holds, the next reply is the final answer.

```python
notes_add2 = r"""

## Runs 102-104: final robustness checks on saved V10 (no further changes)
- dW0 is rank 3 and touches ONLY columns door_pos(0-2), handle_pos(3-5), hinge_qpos(6), handle_qpos(13) + b0. Arm feedback path (joints, vel, eef) untouched.
- Predicted hook overlap with V10 (tip -20): turn median 30-39 / p05 19-30 / min 10-19 (train 34-36 / 23-26 / 14-16); pull 39.9/26.4/23.6. Positive with margin for tip -18 and -22.
- Per-episode realised shift V10: approach -43.9+-0.4, turn -44.0+-0.8, pull -49.7+-2.8 (to -55.9 at low yaw; only adds hook depth, palm corner nearer base). No yaw trend in approach/turn.
- Half-split (run 103): A and g from even episodes differ <1% from full; held-out realised shift differs <=0.14 mm in all phases -> constants are geometry, not episode-specific.
- Threading lever between fingers (run 104): gap at overlap start ~63 mm; outer finger clearance in front of lever train 14-38, predicted 10.6-42; door-side finger clearance behind back face
  train -0.6 mean (52% <0, slides round corner), predicted +5.7 (13% <0). Normal offset +3.5 mm toward door is benign.
- Training env expectation with V10: finger would land on the long lever (crossing clearance about -38..-44 mm) -> no hook -> training success expected to drop strongly. Inherent: lever length not observable before contact.
- SUBMISSION = V10 (/work/edited == /work/best_2). Code: L4,c4,A_v4,G_V4 from runs 41-68; w_b run 88; g_vec,Q_mid run 89; build_affine/G_V10/W_V10 run 91; saved run 100.
"""
with open('/work/notes.md', 'a') as f:
    f.write(notes_add2)
ok = all(np.array_equal(np.load(f'/work/edited/{n_}.npy'), np.load(f'/work/best_2/{n_}.npy')) for n_ in ('W0', 'b0'))
print('edited == best_2:', ok, '| edited tensors:', edited())
print('saved vs in-memory V10: %.1e %.1e' % (float(np.abs(load('W0') - W_V10['W0']).max()), float(np.abs(load('b0') - W_V10['b0']).max())))
print('shapes/dtypes:', load('W0').shape, load('W0').dtype, load('b0').shape, load('b0').dtype, '| finite:', bool(np.isfinite(load('W0')).all() and np.isfinite(load('b0')).all()))
print('LAM', LAM, '| c4', np.round(c4, 4), '| w_b', np.round(w_b, 3), '| g', np.round(g_vec, 3))
print('A_v4 (rad per m):'); print(np.round(A_v4, 2))
a_new = policy_act(current_weights(), OT_); a_old = policy_act(Worig, OT_)
print('target recorded states: mean |action change| per dim', np.round(np.abs(a_new - a_old).mean(0), 2))
print(open('/work/notes.md').read()[-700:])
```