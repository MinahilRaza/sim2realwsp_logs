HYPOTHESIS: the target cube is ~17-20% larger and heavier; the policy's posture-defined hold set point is lowered by the wider/asymmetric finger readings, the bigger cube hangs lower in the fingers, and the heavier payload adds steady-state sag of the joint impedance controller, so the cube hovers ~1.3 cm lower and sags below 0.84 m; a secondary mode is a finger landing on top of the wider cube because the descent carries a lateral offset along the finger axis that the 8 cm opening no longer tolerates for a 4.9 cm rotated cube.

The timing checks pass: the grasp onset moves by at most 2 steps earlier (mean −0.4 steps ≈ ≤0.3 cm higher closing start, within the 0.35 cm extra height of the target cube), and the longest runs of "open" commands while holding are unchanged (mean 6-7 steps in both environments, the fingers integrate the sign of a7 so these brief dips do not release the cube, as the recorded holds show). The forward pass also reproduces the recorded actions to 3e-8, so all my offline evaluations are on exact policy outputs. I will now save the candidate (W0 and b0 of A+B+D: antisymmetrised finger inputs, opening remap slope 1.258 about the open limit, and the exact 1 cm perceive-lower shift of eef z/cube z/joint angles), verify the saved tensors reproduce the candidate's actions, back it up to /work/best_1 and write the notes file; afterwards I will evaluate a fundamentally different alternative (output-gain scaling of the arm rows) for comparison.

```python
import shutil, os
save_edit('W0', cand['W0']); save_edit('b0', cand['b0'])
Wsaved = current_weights()
chk = np.abs(policy_act(Wsaved, O_hover_tg[:500]) - act_w(cand, O_hover_tg[:500])).max()
print('edited tensors:', edited(), ' reproduce candidate: max diff', chk)
print('W0 change norm %.3f (of %.3f), b0 change norm %.3f (of %.3f)' % (np.linalg.norm(Wsaved['W0']-W0o), np.linalg.norm(W0o), np.linalg.norm(Wsaved['b0']-load_original('b0')), np.linalg.norm(load_original('b0'))))
os.makedirs('/work/best_1', exist_ok=True)
for f in os.listdir('/work/edited'): shutil.copy(os.path.join('/work/edited',f), '/work/best_1/'+f)
print('backup:', os.listdir('/work/best_1'))
notes = """# Notes (robot policy repair)

## Diagnosis
- Target env: cube half side 2.38-2.47 cm (vs 1.98-2.17 cm train): target hs ~= 2.4 + 0.5*(hs_train-2.0) cm, i.e. drawn from [2.4,2.5] cm. Cube ~17-20% wider, ~1.6x heavier.
- Target success 17/20 (train 91/100). Failure modes in target:
  1. HOVER SAG (eps 10, 15 fail; 1, 3 marginal): grasp ok, but cube held at mean 0.850 m (train 0.863), ep10/15 sag to 0.839 at the end.
     Causes (counterfactuals on hover states, vz proxy = joint action -> eef z vel via data Jacobian):
     a) finger readings while holding are wider AND asymmetric (q1+q2 = -0.0045 vs -0.0008 train). Network's response to the common-mode
        finger direction is untrained (|w56+w57|=2.1 vs |w56-w57|=2.7) and suppresses lift: substituting training-like fingers raises
        hover lift command 0.00043 -> 0.00077. Finger 2 drives most of it (q2 -> -0.0205 alone: 0.00089).
     b) heavier payload -> steady-state sag of joint impedance controller (~0.7 cm = need/slope, slope 0.0006/cm with consistent posture shift).
     c) bigger cube hangs ~0.5 cm lower relative to grip site (dz -0.006 vs -0.001).
  2. TOP COLLISION (ep 2 fails; eps 6,16,18 recover): descent has lateral offset along finger axis (set point +0.8 cm in g2c y, residual sd 0.65 cm);
     8 cm opening tolerates it for 4.2 cm cube, but 4.9 cm rotated cube: offset+half-extent > 4 cm in ~30% of approaches.
- Policy is deterministic: policy_act reproduces recorded actions (3e-8).

## Edits (all in W0/b0, acting on normalised inputs)
- A: antisymmetrise finger input columns (56,57) and (58,59): w_i=(w_i-w_j)/2, w_j=-(w_i-w_j)/2. Identical on symmetric inputs; removes untrained common-mode response.
     target hover vz 0.00043->0.00058; approach |da|<0.003.
- B: opening remap about open limit (slope 1.258 = (0.04-0.0205)/(0.04-0.0245)): fingers perceived as if cube were training size. target hover vz -> 0.00067.
- D: perceive-lower by 1 cm: eef z, cube z bias and joint angles shifted by Jp[:,2]*(-0.01) with exact cos/sin rotation. Exact (edited net on obs == orig net on shifted obs, 2e-5).
     Quasi-static prediction: target hover cube z mean 0.854->0.864, min 0.842->0.852; train hover 0.865->0.875 (max 0.90).
- Combined A+B+D(-1cm) SAVED (run 32) and backed up in /work/best_1. Per-phase: early/approach |da|~0.04, closing descent 0.0002 m/step slower,
  onset <=2 steps earlier, hover release fraction 0.20->0.24 (train), 0.27->0.30 (target). Gripper integrates sign(a7) so fine.
- Lateral edits considered: bias +0.8cm on g2c y centres descent but hover vz 0.00043->-0.00004 (entangled) -> rejected; gain x2 on g2c y saturates joint 3 (29%) -> too risky; x1.5 maybe.
  Predicted collision fraction (2.45cm cube): 34% base, 20% at x1.5, 10% at x2 (crude model).
"""
open('/work/notes.md','w').write(notes); print('notes written')
```