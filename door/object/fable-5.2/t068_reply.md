HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (tip ends ~20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its palm and fingers at the handle site, only catches the lever tip, slips off at about 0.8-1.0 rad of handle turn, and the latch never releases.

Force is not a concern: from a handle angle of about 0.5 rad to 0.9 rad the spring torque rises by 80% but the joint loads change by 0.03 action units or less on joints 1, 2 and 4, so the measured loads are dominated by the arc constraint and not by the spring; the spring's share is a few percent of the available authority and a 1.6x shorter moment arm leaves ample margin. With geometry, start transient, shift-vector accuracy and force all checked, I will now save the V4 edit: W0 and b0 are changed so that the network evaluates the original policy on a virtual observation in which the hand, the arm joints and the relative positions are displaced 45 mm outward along the lever (rank-3 update of W0). The offline check for the saved weights: reloading them must reproduce the in-memory V4 actions on training and target observations to float precision, the saved tensors must keep name, shape and dtype, and evaluating in the stored precision must not change actions by more than about 1e-4. I also keep a copy in /work/best_1 and write the notes.

```python
import shutil
W0_orig = load_original('W0'); b0_orig = load_original('b0')
print("orig dtypes:", W0_orig.dtype, b0_orig.dtype, "| shapes", W0_orig.shape, b0_orig.shape)
# recompute the edit explicitly from its ingredients (A_v4 -> G_V4 ; L4, c4)
G_final = G_from_A(A_v4, Qxy4, Qz4)
M_final = (G_final / sig[:, None]) @ L4 * sig[None, :]
W0_new = W0_orig.astype(np.float64) @ (np.eye(64) + M_final)
b0_new = b0_orig.astype(np.float64) + W0_orig.astype(np.float64) @ ((G_final / sig[:, None]) @ (L4 @ mu + c4))
print("matches W_V4:", np.abs(W0_new - W_V4['W0']).max(), np.abs(b0_new - W_V4['b0']).max())
print("sig == sqrt(obs_var+eps):", np.abs(sig - np.sqrt(np.asarray(NORM['obs_var']) + float(NORM['epsilon']))).max(), "| mu == obs_mean:", np.abs(mu - np.asarray(NORM['obs_mean'])).max())
print("max |W0_new| %.2f (orig %.2f) | max |b0_new| %.2f (orig %.2f)" % (np.abs(W0_new).max(), np.abs(W0_orig).max(), np.abs(b0_new).max(), np.abs(b0_orig).max()))
save_edit('W0', W0_new.astype(W0_orig.dtype)); save_edit('b0', b0_new.astype(b0_orig.dtype))
print("edited():", edited())
Wcur = current_weights()
print("saved dtypes:", Wcur['W0'].dtype, Wcur['b0'].dtype, "| other tensors unchanged:", all(np.array_equal(Wcur[k], load_original(k)) for k in ['W1', 'b1', 'W2', 'b2']))
a_saved_tr = policy_act(Wcur, O_trn_all[sel]); a_mem_tr = policy_act(W_V4, O_trn_all[sel])
a_saved_tg = policy_act(Wcur, OT); a_mem_tg = policy_act(W_V4, OT)
print("saved vs in-memory V4 actions: train max diff %.2e, target max diff %.2e" % (np.abs(a_saved_tr - a_mem_tr).max(), np.abs(a_saved_tg - a_mem_tg).max()))
# float32 forward pass by hand (in case the evaluator runs in single precision)
def fwd32(Wd, O):
    x = np.clip((O.astype(np.float32) - np.asarray(NORM['obs_mean'], np.float32)) / np.sqrt(np.asarray(NORM['obs_var'], np.float32) + np.float32(NORM['epsilon'])), -np.float32(NORM['clip_obs']), np.float32(NORM['clip_obs']))
    h0_ = np.tanh(x @ Wd['W0'].astype(np.float32).T + Wd['b0'].astype(np.float32)); h1_ = np.tanh(h0_ @ Wd['W1'].astype(np.float32).T + Wd['b1'].astype(np.float32))
    return np.clip(h1_ @ Wd['W2'].astype(np.float32).T + Wd['b2'].astype(np.float32), -1, 1)
print("float32 forward vs float64 in-memory: target max diff %.2e, train max diff %.2e" % (np.abs(fwd32(Wcur, OT) - a_mem_tg).max(), np.abs(fwd32(Wcur, O_trn_all[sel]) - a_mem_tr).max()))
os.makedirs('/work/best_1', exist_ok=True)
for f_ in os.listdir('/work/edited'):
    shutil.copy(os.path.join('/work/edited', f_), os.path.join('/work/best_1', f_))
print("files in /work/edited:", os.listdir('/work/edited'), "| best_1:", os.listdir('/work/best_1'))
```