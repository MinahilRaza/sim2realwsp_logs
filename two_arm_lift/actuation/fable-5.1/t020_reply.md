HYPOTHESIS: robot0's joint controller is underdamped in the target (fitted ζ≈0.6 vs ≈1.1 in training, kp≈50 unchanged; robot1 unchanged); the policy's learned velocity-damping terms are tuned for the critically damped arm and are ≈1.3–1.9 action-units/(rad/s) too weak per robot0 joint, so it overshoots and knocks/tilts the pot.

Across all plausible damping-ratio pairs the required extra feedback is 1.9 (joints with no learned damping) down to 1.3 (joints with strong learned damping) units per rad/s, so a uniform c=2 slightly over-damps every joint — the safe side — while keeping the per-step velocity decay ≥0 and the pulse displacement within ~15% of training. I now save this edit (W0, b0, W1, b1, W2, b2 all touched: 7 freed units per layer with bias compensation, plus the damping pathway), verify that the saved weights reproduce the in-memory network, copy to /work/best_1 and write the notes. The confirming check is that current_weights() gives identical actions to WB on recorded states.

```python
import shutil, json
c_vec = np.full(7, 2.0)
WB = build_damping(c_vec, alpha=1.5)
for k in NAMES: save_edit(k, WB[k])
print("edited:", edited())
Wcur = current_weights()
print("max diff saved vs built:", max(np.abs(Wcur[k]-WB[k]).max() for k in NAMES))
print("max action diff policy_act vs my forward:", np.abs(np.clip(preclip_from_x(WB, normalize(tg['obs'][0,:50])),-1,1) - policy_act(Wcur, tg['obs'][0,:50])).max())
if os.path.exists('/work/best_1'): shutil.rmtree('/work/best_1')
shutil.copytree('/work/edited', '/work/best_1')
notes = """# WSP notes (TwoArmLift, robot0 damping)
## Diagnosis
- Target env: initial states identical to training (same seeds); divergence from step 1 only in robot0 joints: first-step joint velocity 1.17x
  for ALL robot0 joints (0.1028 vs 0.0878 rad/s), robot1 bit-identical at step 1.
- Second-order fit qdd = K(target-q) - D qd (exact matrix exponential, dt=0.05): robot0 train K~50 D~16 (zeta~1.0-1.2), robot0 TARGET K~50 D~8
  (zeta~0.6; first-step analytic match says 0.5); robot1 unchanged (zeta~1.1-1.2 both). => robot0 controller damping halved in target.
- Mechanism: policy re-anchors target to current q every step, so arm momentum is never corrected by the controller; unit action pulse moves a
  joint 0.015 rad (zeta .5) vs 0.008 (zeta 1). Robot0 overshoots handle (ep0: d0 0.043 -> 0.082), knocks/tilts pot; grasp0 fails (eps 0,5,15,19)
  or pot tilts so grasp1 fails (eps 7-10). Target failures 10/20 selected.
- Policy already has learned damping: d(a_j)/d(v_j) = [-3.9,-0.06,-1.7,-4.2,-3.9,-2.1,-1.6] per rad/s (finite differences, train states),
  distributed over many units (top10 units carry ~1/3). Model: need extra c~1.9 (c0=0) .. 1.3 (c0=4) per rad/s to restore training vdecay.
## Edits tried
- A: scale W0 cols 40-46 (robot0 vel) by s: s=1.5 slopes [-5.5,-0.14,-2.2,-6.1,-5.6,-3.1,-2.4], weak on joints 1,2 (wrong sign corr on j1),
  collateral on robot1/gripper actions 0.05-0.14 mean |da| at s=2. Rejected as blunt.
- C: scale W2 rows 0-6: reduces learned damping -> counterproductive (not used).
- B (SAVED, /work/best_1): explicit velocity feedback for robot0 joints. Freed 7 cheapest layer0 units [7,20,230,17,221,223,88] and 7 cheapest
  layer1 units [150,107,155,71,76,70,166] (mean activation moved into next bias; combined ablation cost mean|da|~0.03-0.05, no sign flips).
  Pathway: h0=tanh(1.5 v_j), h1=tanh(h0), a_j += -(2.0/1.5) h1  => ~ -2 v_j per rad/s. Edited slopes [-5.6,-2.0,-3.8,-6.2,-5.5,-4.0,-3.3].
  Model check: target+edit vdecay/pulse-disp match training original within ~15%, stable for zeta 0.4-0.6; train env becomes slightly
  over-damped (vdecay -0.06..0.27).
"""
open('/work/notes.md','w').write(notes); print("notes written")
```