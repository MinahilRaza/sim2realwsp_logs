HYPOTHESIS: The target environment corrupts only the pot-position measurement (constant +0.0099 m world-x bias plus iid ≈3 mm per-axis noise in pot_pos, handle0/1_xpos, gripper0/1_to_handle); the policy servos its grip sites to the biased handle positions, displacing the grasp points by about 1 cm (robot0 blocked above handle0, closing on nothing, or marginal grasps that slip), while the noise alone is nearly harmless.

Run 16 rules out a second difference: the one-step joint model has the same residuals on target successes as on their training twins (robot0: 0.14/0.30/0.54/0.40 vs 0.14/0.31/0.54/0.37 mrad on joints 0-3) and in the pre-contact window; the larger residuals occur only in failed target episodes, where the arms spend hundreds of steps pushing against the pot. Free gripper closing speed is identical (−4.09 vs −4.03 mm per step for robot0, −4.04 vs −3.87 for robot1) and the action timing is identical (correlations 0.962/0.971 vs 0.961/0.971). So the arms, grippers and pot are physically unchanged and the measurement error is the whole difference. The saved edit stays as it is. This last run only re-verifies the stored tensor against the formula, confirms nothing else is in /work/edited, and writes the final state to the notes; after that I will give the final answer.

```python
We = current_weights()
b0_expected = load_original('b0') - load_original('W0')[:, xcols] @ (0.00989 / std[xcols])
print('edited tensors:', edited(), ' files:', os.listdir('/work/edited'))
print('stored b0 equals formula: max diff %.2e' % np.abs(We['b0'] - b0_expected).max())
print('shapes ok:', all(We[n].shape == tuple(SHAPES[n]) for n in NAMES), ' other tensors untouched:', all(np.array_equal(We[n], load_original(n)) for n in NAMES if n != 'b0'))
print('best_1 copy identical:', np.array_equal(np.load('/work/best_1/b0.npy'), We['b0']))
print('finite:', np.isfinite(We['b0']).all(), ' b0 change: rms %.4f, max %.4f, units changed by >0.1: %d of 256' % (
    np.sqrt(((We['b0'] - load_original('b0')) ** 2).mean()), np.abs(We['b0'] - load_original('b0')).max(), (np.abs(We['b0'] - load_original('b0')) > 0.1).sum()))
# final summary numbers on real target data
O = obs_tg.reshape(-1, 119).astype(np.float64); O_deb = O.copy(); O_deb[:, xcols] -= 0.00989
print('real target obs: rms(orig - intended) %.4f -> rms(edit - intended) %.2e' % (np.sqrt(((policy_act(W, O) - policy_act(W, O_deb)) ** 2).mean()), np.sqrt(((policy_act(We, O) - policy_act(W, O_deb)) ** 2).mean())))
open('/work/notes.md', 'a').write("""
## Run 15-17 (final)
- Robustness of saved edit: true bias 6-14 mm -> systematic action error <= 0.016 (orig 0.023-0.054); with 6 mm noise still better than orig.
- No second difference: one-step joint model residuals equal in target successes vs train twins and pre-contact; gripper closing speed equal; action timing equal;
  lift->success duration 38.3 (train) vs 39.3 (target) steps.
- FINAL EDIT (saved in run 14, verified run 17): b0 <- b0 - W0[:, [0,7,10,13,16]] @ (0.00989 / std[those cols]). Only b0 changed. Copy: /work/best_1.
- Expected: target success back to about training level (~85%, was ~77% est.); training env expected to drop to roughly 75-80% (mirror-image offset).
""")
```