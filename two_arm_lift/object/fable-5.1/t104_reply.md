HYPOTHESIS: The target pot body is ~1.2x larger (handles 2.8 cm higher, 1.4 cm further out); the policy's feed-forward descent brings the fingertips onto the top of the handle loop earlier (while the down command is still strong) and further inboard than in training, where the hand wedges instead of sliding onto the bar as it does in training.

Candidate 3 is on at every one of the 21 target stall onsets (gate 0.49–1.0 at t0, identical to candidate 2); the only coverage it gives up is in two 400+-step static stalls after the policy's gripper output has drifted and the fingers have half-closed (seed 0 arm1 from t≈100, seed 30 arm1) — stretches that only matter if the float had already failed for 80+ steps. Against that it removes the systematic t=0 shoulder reversal in ~25% of target episodes and never floats with closed fingers, while leaving grasp/hold phases untouched. I therefore adopt candidate 3 (gripper-open threshold 0.025, 2 mm transition, all other parameters as in candidate 2): I save it, copy it to /work/best_3, and verify the saved tensors reproduce the forward passes used in the checks.

```python
import shutil
for n in NAMES: save_edit(n, W3[n])
if os.path.exists('/work/best_3'): shutil.rmtree('/work/best_3')
shutil.copytree('/work/edited', '/work/best_3')
Wchk = {n: load(n) for n in NAMES}
print('saved == W3:', all(np.array_equal(Wchk[n], W3[n]) for n in NAMES), ' edited():', edited())
gc0, gc1 = gate_act(O_tg, Wchk); print('gate-on steps target from saved:', int((gc0>0).sum()), int((gc1>0).sum()))
print('files best_3:', sorted(os.listdir('/work/best_3')))
```