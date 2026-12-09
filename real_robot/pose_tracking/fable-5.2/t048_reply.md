HYPOTHESIS: Two causes: (1) the policy's fast frame-to-frame velocity feedback has a loop gain well above 1 once the robot's 0.2 s look-ahead at 10 Hz passes fast action changes to the arm, producing the limit cycle; (2) the arm pathway reads the measured body pitch and roll and holds the fingertip 0.03-0.07 m off the goal until the body reaches the commanded pose, which never happens with the body frozen.

The last breadth tests pass. Run as one chain from the (0.8, 0, 0.4) start, the edited policy settles all four target goals in the robot-side loop with the ideal shoulder, with shoulder play and with training-level noise (0.023-0.027, 0.015-0.021, 0.010-0.015 and 0.007-0.008 m), where the original fails all four. On 100 goals shifted by up to 5 cm it succeeds in 97 with none oscillating (original 6), and with the body 0.03 rad off in pitch or roll or 2 cm low it stays at 99 of 100. I will now save the edit, writing it out explicitly from the original weights so the block stands alone: in `W0`, each of the six arm joint velocity inputs and three tip velocity inputs is read as half the mean of its six history-frame columns, and the ten action-history columns of the pitch and roll outputs receive 0.8/10 of the body pitch and roll reading. The checks that should hold on the reloaded weights are: identical to the tested candidate; static hold error for the four goals about 0.033, 0.018, 0.009, 0.008 m; fast-band action reduction of at least 3 on a2-a5 on the recorded oscillation; 99 of 100 in the robot-side loop and at least 94 of 100 in the training-side model.

```python
W0_orig = np.asarray(load_original('W0'), dtype=np.float64)
W0_new = W0_orig.copy()
# (1) velocity reading: each arm joint velocity (frame offsets 7..12) and tip velocity (offsets 20..22) is read as 0.5 * mean over the 6 history frames
S_VEL = 0.5
for off in list(range(7, 13)) + [20, 21, 22]:
    cols = [12 + 23*h + off for h in range(6)]
    W0_new[:, cols] = S_VEL * W0_orig[:, cols].sum(axis=1, keepdims=True) / 6.0
# (2) body routing: the first layer reads body pitch (obs 9, gravity x = obs 6) and roll (obs 10, gravity y = obs 7, opposite sign)
#     additionally from the policy's own pitch / roll commands (action outputs 6, 7) averaged over the 10 action-history slots
KAPPA = 0.8
d_pitch = 0.18 * (W0_orig[:, 9] + W0_orig[:, 6]); d_roll = 0.20 * (W0_orig[:, 10] - W0_orig[:, 7])
for l in range(10):
    W0_new[:, 150 + 9*l + 6] += KAPPA * d_pitch / 10.0
    W0_new[:, 150 + 9*l + 7] += KAPPA * d_roll / 10.0
print('same as tested candidate F2:', np.abs(W0_new - WF2['W0']).max())
save_edit('W0', W0_new.astype(load_original('W0').dtype))
print('edited tensors:', edited())

Wsaved = {k: np.asarray(v, dtype=np.float64) for k, v in current_weights().items()}
print('max |saved - intended| W0: %.2e ; other tensors unchanged: %s' % (np.abs(Wsaved['W0'] - W0_new).max(), all(np.array_equal(np.asarray(current_weights()[k]), np.asarray(load_original(k))) for k in NAMES if k != 'W0')))
print('columns changed: %d of 240; relative change of W0 (Frobenius) %.3f' % ((np.abs(Wsaved['W0'] - W0_orig).max(0) > 0).sum(), np.linalg.norm(Wsaved['W0'] - W0_orig)/np.linalg.norm(W0_orig)))
xt = T['obs'][1, 100]; print('policy_act vs own forward on saved weights:', np.abs(act_of(current_weights(), xt[None])[0] - fwd(Wsaved, xt.astype(float))).max())

t0 = time.time()
print('static hold error, four target goals:', [round(float(np.linalg.norm(fixed_point(Wsaved, HOLD[k]['tgt'], HOLD[k]['q'], HOLD[k]['a'], f1x=HOLD[k]['f1x'])[2])), 3) for k in range(4)])
_ = reduction_fast([('saved edit', Wsaved)])
report('robot-side, saved (ideal)', sim_target_batch(Wsaved, TGT_tr, Q0_tr, AH0_tr)); report('robot-side, saved (play)', sim_target_batch(Wsaved, TGT_tr, Q0_tr, AH0_tr, play=(0, 0.012, 0, 0, 0, 0)))
a = sim_train_batch2(Wsaved, TGT_tr, Q0_tr, AH0_tr, F1_tr); print(f'training-side model, saved: success {a["ok"].sum()}/100 (original 94), oscillating {(a["vmax"] > 0.2).sum()}, latched {a["latched"].sum()}')
import shutil; shutil.copytree('/work/edited', '/work/best_1', dirs_exist_ok=True); print('copied to /work/best_1:', os.listdir('/work/best_1'), ' time %.0f s' % (time.time() - t0))
```