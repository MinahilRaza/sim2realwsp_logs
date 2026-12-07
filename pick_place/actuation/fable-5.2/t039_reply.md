HYPOTHESIS: The target environment makes the arm about 0.71x as fast (joint stiffness roughly halved with critical damping, i.e. the training arm slowed in time by 0.71) and delays every action by two control steps; the policy's decisions depend on the joint speed it reads, so the slower arm produces premature gripper closing and sustained finger oscillation during the approach, which knocks the carton over or gives a bad grasp in most failed episodes; the dead time adds small oscillations but is not the main cause.

The closing statistics define the residual risk. In training, 31% of closings are quick (9 steps or fewer) and 69% are gradual (median 17 steps, 6 command sign changes), regulated by rapid switching while the hand descends, and the gradual ones succeed more often (0.95 against 0.79). With two steps of dead time that fine regulation becomes coarser: the recorded target grasps that went on to lift show finger re-openings of 0.009-0.019 m during closing in episodes 6, 7, 8 and 12, all of which still succeeded, while episodes 0, 3, 4 and 17 closed in 4-10 steps without re-opening. So bounces during closing are survivable, and I found no single-observation edit that reduces them (weakening the finger-velocity brake would close the fingers ahead of the descent and grip too near the carton top). I therefore keep the velocity-reading edit as the final fix. In this last run I confirm that the submitted files in /work/edited equal the saved best copy and reproduce the counterfactual, re-derive the 0.71 factor from the saturated speeds of all joints as a final check of the constant, and update the notes with the remaining results.

```python
# final verification of the submitted edit
Wc = current_weights(); W_orig = {n: load_original(n) for n in NAMES}
print('edited tensors:', edited())
for n in NAMES:
    same = np.array_equal(Wc[n], W_orig[n])
    print(f'  {n}: shape {Wc[n].shape} dtype {Wc[n].dtype} unchanged={same}')
b1_W0 = np.load('/work/best_1/W0.npy'); b1_b0 = np.load('/work/best_1/b0.npy')
print('submitted == /work/best_1:', np.array_equal(b1_W0, Wc['W0']), np.array_equal(b1_b0, Wc['b0']))
ref_W = make_velread(W_orig, 0.71)
print('submitted == recomputed edit: max |dW0|', float(np.abs(ref_W['W0'] - Wc['W0']).max()), ' max |db0|', float(np.abs(ref_W['b0'] - Wc['b0']).max()))
print('column scale check W0_new/W0_old on columns 35-41:', np.round(np.median(Wc['W0'][:, 35:42] / W_orig['W0'][:, 35:42], 0), 4), ' other columns changed:', bool(np.abs(np.delete(Wc['W0'] - W_orig['W0'], np.arange(35, 42), 1)).max() > 0))
allo = np.concatenate([obs_tg.reshape(-1, 64), obs_tr.reshape(-1, 64)])
print('counterfactual reproduction on all recorded states (both environments): max abs diff', float(np.abs(policy_forward(Wc, allo)[5] - policy_forward(W_orig, Xread(allo, 0.71))[5]).max()))

# re-derive the speed ratio from saturated runs (free motion, steps < 250), all joints
st = sat_speed(obs_tr[:, :250], act_tr[:, :250], 10); sg = sat_speed(obs_tg[:, :250], act_tg[:, :250], 10)
ratios = np.array([sg[j][0] / st[j][0] for j in range(7)])
print('saturated speed ratio target/training per joint (steps < 250):', np.round(ratios, 3), ' mean', ratios.mean().round(3), ' n target', [sg[j][1] for j in range(7)])

with open('/work/notes.md', 'a') as f:
    f.write("""
## Further checks (runs 31-38)
- Edited net in target has velocity loop gain equal to original net in training (e.g. joints 0,4,5: -0.68,-0.57,-0.32 vs -0.59,-0.56,-0.40);
  command swings on recorded target states unchanged; inputs as read stay in training range (p95 2.0-2.5 both).
- Speed ratio at task events: mid-approach 0.72, lift 0.70, mid-carry 0.69, release: target vel/0.71 = training vel joint by joint.
- Sustained flapping needs close commands in open / re-opening finger states: original 15% / 44-51%, edited 1% / 4-5% (training 6%).
- Emulated slow arm on all 100 training approaches (vel x0.71): original close share 0.18 -> 0.62 in 100% of episodes, all carton regions;
  edited net returns exactly to training commands.
- Phase table: edit changes gripper cmd in approach/closing, holding unchanged (0.97), release ~1 step later in target.
- Residual risk: dead time makes gradual closings (69% of training grasps) bounce (recorded target re-openings 0.009-0.019 m, still succeeded).
  No single-observation edit found that helps; weakening the finger brake would close ahead of the descent.
## FINAL = /work/best_1 = /work/edited (run 33): W0[:,35:42]/0.71 + b0 mean term. Expected target ~75-85%; training somewhat below 86%.
""")
print('notes updated')
```