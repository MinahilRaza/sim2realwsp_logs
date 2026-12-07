HYPOTHESIS: All 8 action channels are applied 2 steps late and the arm joints track with kp about 30 instead of 50; with only 60% of the training force on the unsaturated load-carrying joints (above all the base joint 0, which is commanded at about half strength while joints 2 and 3 are saturated) the gripper cannot keep pushing the handle along its arc, the posture reaches the end of the policy's posture schedule while the handle is still near 1.09 rad, and it ends in a friction-locked stall; the delay additionally leaves the wrist velocity loops marginal, which limits where gain can be restored.

The exact kinematics show which joints push the handle. Near the stall the handle point moves along (0.70, -0.13, -0.70), forward and down, on a radius of 0.128 m, and the joints whose motion carries the end-effector along that direction are the elbow (0.17-0.29 m/rad), joint 2 (0.18), joint 0 (0.10), joint 1 (0.12 in training, only 0.02 at the stall posture) and joint 4 with negative sign (-0.07). The stall commands match that pattern: joints 2 and 3 at the limit, joint 0 at 0.47, joint 4 at -0.51. So the arm is pushing the right way, with joints 2 and 3 exhausted and the base joint, which moves the most mass and can therefore supply the most torque per unit command, at half command. That supports restoring gain on row 0 in particular; this last step relies on my rough expectation of the arm's inertia distribution, which I cannot verify from the data. I will now run the stated offline checks on the final candidate (rows 0, 1, 2, 3, 5 scaled by 1.539, wrist velocity readings scaled by 1/1.539): delivered force in turn and stall states, sign agreement and saturation of commands by phase in both datasets, and the loop roots for both plants.

```python
GW = 1.0 / S154
W_final = make_edit4(loaded(S154), {4: GW, 6: GW})
print('output scale on rows 0,1,2,3,5: %.4f ; wrist velocity reading (joints 4, 6): %.4f' % (S154, GW))

# check 1: delivered force
f_turn = delivered(W_final, O_tg_turn, 30.0).mean(0); f0 = delivered(W, O_tg_turn, 30.0).mean(0)
print('CHECK 1 delivered force, target turn states: original/training', (f0 / ref)[[0, 1, 2, 3, 5]].round(2), ' edited/training', (f_turn / ref)[[0, 1, 2, 3, 5]].round(2))
print('         stall states: training-env equivalent', delivered(W, stall, 50.0).mean(0).round(2), '\n         original', delivered(W, stall, 30.0).mean(0).round(2), '\n         edited  ', delivered(W_final, stall, 30.0).mean(0).round(2))

# check 2: command agreement by phase (clipped), both datasets
print('\nCHECK 2 clipped commands, edited vs original, by phase: mean original | mean edited | sign-flip fraction (|a|>0.1) | saturated fraction orig -> edited | gripper row max |diff|')
for ph, O in PH.items():
    a0 = np.clip(policy_forward(W, O)[-1], -1, 1); a1 = np.clip(policy_forward(W_final, O)[-1], -1, 1)
    big = np.abs(a0[:, :7]) > 0.1
    flips = ((np.sign(a0[:, :7]) != np.sign(a1[:, :7])) & big).sum(0) / np.maximum(big.sum(0), 1)
    print(f'{ph:13s} orig {a0[:, :7].mean(0).round(2)}\n{"":13s} edit {a1[:, :7].mean(0).round(2)}\n{"":13s} flips {flips.round(3)}  sat {(np.abs(a0[:, :7]) >= 1).mean():.2f} -> {(np.abs(a1[:, :7]) >= 1).mean():.2f}  gripper mean|diff| {np.abs(a0[:, 7] - a1[:, 7]).mean():.3f}')

# check 3: loop roots, both plants
print('\nCHECK 3 linearised loop')
for lab, S in (('approach', S_app_tg), ('turn', S_turn_tg), ('pull', S_pull_tg), ('hold', S_hold_tg)):
    print(f'  target plant delay 2, {lab:8s} original:', mode_table(W, S, PL_TG, 2)); print(f'  {"":30s} edited  :', mode_table(W_final, S, PL_TG, 2))
for lab, S in (('approach', S_app_tr), ('turn', S_turn_tr)):
    print(f'  train plant delay 0, {lab:8s} original:', mode_table(W, S, PL_TR, 0)); print(f'  {"":30s} edited  :', mode_table(W_final, S, PL_TR, 0))
```