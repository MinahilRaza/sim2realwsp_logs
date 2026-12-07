HYPOTHESIS: The target cube is about 17% larger and 4.8 times heavier; three effects of modest size add up to a hover about 1 cm lower (load against the policy's finite-gain height feedback, posture following the wider finger opening, cube sitting lower in the fingers), which leaves the cube at the edge of the 0.84 m success height, most of all in corner-to-corner grasps; in addition the policy's sideways alignment leaves the grip site up to 1.6 cm short of cubes on the +y side, a weakness that exists in training too and that the larger cube makes more frequent and harder to recover from.

The checks pass for a boost of four times the load difference attached to unit 125. The predicted rise is 13.6 mm in the target (11.8-15.6 mm across the 19 held episodes), giving a mean cube height of 0.864 m, equal to the training mean, with the lowest episode at 0.854 m and none below 0.85 m. Reach actions change by 0.0004-0.0014 on average, the gripper command is untouched, and during closing and lift-off the only change is about +0.09 of lift command. The edited policy's height stiffness at the new equilibrium is 13.5 against 13.05 originally, so the feedback is intact. In the training environment the predicted rise is 13.3 mm, to a mean of 0.877 m. If the boost acts 30% weaker than modelled, the lowest target episode is still at 0.850 m. Five times gives 3.5 mm more but puts typical face grasps above the 99th percentile of hold heights seen in training, so I choose four, which restores the trained hover on average. I will now save this edit to W2 and b2, reload the saved weights, confirm the forward pass reproduces the evaluated policy and that only column 125 of W2 and the arm entries of b2 changed, and keep a copy.

```python
import os, shutil
k_boost = 4.0
f8 = k_boost * f_load                      # f_load[:7] = d_load = a_eq(target hold) - a_eq(train hold); gripper entry 0
print('boost vector f (added in full when unit 125 = +1, zero when unit 125 = -1):', f8.round(4))

W2_new = load_original('W2').copy(); b2_new = load_original('b2').copy()
W2_new[:, 125] += f8 / 2
b2_new += f8 / 2
print('W2[:,125] before:', load_original('W2')[:, 125].round(4)); print('W2[:,125] after :', W2_new[:, 125].round(4))
print('b2 before:', load_original('b2').round(4)); print('b2 after :', b2_new.round(4))
save_edit('W2', W2_new.astype(load_original('W2').dtype))
save_edit('b2', b2_new.astype(load_original('b2').dtype))
print('edited tensors:', edited())

Wcur = current_weights()
for n in NAMES:
    d = np.abs(Wcur[n] - load_original(n))
    print('  %-3s changed entries: %d, max abs change %.4f' % (n, (d > 0).sum(), d.max()))
chg = np.argwhere(np.abs(Wcur['W2'] - load_original('W2')) > 0)
print('  W2 changed (row, col):', chg.tolist())

# reproduce the evaluation with the saved weights
Wref = boost_edit(W, [125], f8)
o_chk = np.concatenate([tg['obs'].reshape(-1, 60), tr['obs'][:20].reshape(-1, 60)], 0)
print('saved policy vs evaluated candidate, max abs output diff: %.2e' % np.abs(policy_forward(Wcur, o_chk)[-1] - policy_forward(Wref, o_chk)[-1]).max())
res_saved = full_eval(Wcur, '\n=== saved edit (unit 125 lift boost, 4 x load difference) ===')

os.makedirs('/work/best_1', exist_ok=True)
for fn in os.listdir('/work/edited'):
    shutil.copy(os.path.join('/work/edited', fn), os.path.join('/work/best_1', fn))
print('copied to /work/best_1:', os.listdir('/work/best_1'))

with open('/work/notes.md', 'a') as f:
    f.write(r"""
## Run 26-28: main edit SAVED (copy in /work/best_1)
- Finger-opening -> lift dependence is distributed (201/256 h0 units read fingers; h1 net -0.017 = -0.126 + 0.109 over many units): not cut.
- SAVED EDIT (run 28): W2[:,125] += f/2, b2 += f/2 with f[:7] = 4 * d_load, f[7] = 0.
  d_load = [0.0004 -0.0928 -0.0058 0.0473 -0.0003 0.0461 -0.002]. Output gets f*(1+h125)/2: ~0 in reach, ~f in grasp mode.
- Predicted (equilibrium solver): target dz +13.6 mm [11.8,15.6], cube_z mean 0.8641 min 0.8542 (was 0.8505/0.8388), 0 eps < 0.85.
  train dz +13.3 mm, cube_z 0.8767. Reach mean|da| 0.0004-0.0014; a7 untouched; stiffness 13.05 -> 13.5.
  30% weaker boost: target min 0.8497. k=5: +17.2 mm (min 0.8579) but above 99th pct of trained hold heights.
- Remaining known target failure: sideways collisions (~1 in 5 episodes exposed, ~1 in 4 of those fail).
""")
```