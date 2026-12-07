HYPOTHESIS: In the target environment the arm's joint actuation is weaker and delayed (the same command gives about 1/1.54 of the training joint motion, roughly two steps late), so the handle-turning push from joint 1 is backed off by the policy's posture schedule before the latch releases at about 1.2 rad, and the handle stalls at 1.0-1.16 rad.

Run 87 supports the model on data it was not calibrated on. In the stall episodes the handle rate matches 0.2*(a1 - 0.45) rad/s across handle angles 0.8-1.15 rad and all command levels (for example 0.108 measured against 0.103 predicted, 0.073 against 0.077, 0.023 against 0.025). In the target successes the rate at full push does not collapse near release; it rises from 0.14-0.17 rad/s to 0.24-0.29 rad/s between 1.10 and 1.20 rad. So the constant-threshold assumption is, if anything, conservative, and holding the push near saturation through 1.0-1.2 rad is what distinguishes the successes. The table also shows the weaker actuation directly: at full joint-1 command the training handle rate is 0.26-0.46 rad/s against 0.14-0.29 in target successes and 0.11-0.12 in the stall placements. I am keeping the submitted edit. As a last step I will recompute it from the original weights in one self-contained block, with the bias correction written out so that each reading is scaled about zero raw velocity or acceleration, and check that it reproduces `/work/best_3`. If it matches I will save it again so a single run documents the submitted weights, then update the notes.

```python
import numpy as np, os, shutil

Wo = {n: load_original(n) for n in NAMES}
mean = np.asarray(NORM["obs_mean"], dtype=np.float64); var = np.asarray(NORM["obs_var"], dtype=np.float64); eps_n = float(NORM["epsilon"])
std = np.sqrt(var + eps_n)

FACTOR = 3.0          # joint-1 output row: keeps the push saturated ~0.17 rad of joint-1 travel longer (measured deficit / 0.96 rad handle per rad q1, ramp -3.85 per rad)
ACT_RATIO = 0.65      # = B_target / B_train = 1 / 1.539 (measured joint response per unit command)

W2n_ = Wo["W2"].astype(np.float64).copy(); b2n_ = Wo["b2"].astype(np.float64).copy()
W2n_[1] *= FACTOR; b2n_[1] *= FACTOR

W0n_ = Wo["W0"].astype(np.float64).copy(); b0n_ = Wo["b0"].astype(np.float64).copy()
for col, s in ((39, ACT_RATIO), (41, ACT_RATIO), (43, 1.0 / FACTOR)):   # joint_vel[4], joint_vel[6], joint_acc[1]
    # reading scaled about zero RAW value: W*(s*obs - mean)/std = s*W*x + (s-1)*W*mean/std
    b0n_ += (s - 1.0) * Wo["W0"][:, col].astype(np.float64) * mean[col] / std[col]
    W0n_[:, col] *= s

new = {"W0": W0n_.astype(Wo["W0"].dtype), "b0": b0n_.astype(Wo["b0"].dtype), "W2": W2n_.astype(Wo["W2"].dtype), "b2": b2n_.astype(Wo["b2"].dtype)}
ok_all = True
for n, arr in new.items():
    ref = np.load(f"/work/best_3/{n}.npy")
    d = np.abs(arr.astype(np.float64) - ref.astype(np.float64)).max()
    print(f"{n}: max |recomputed - best_3| = {d:.3e}  (max |best_3 - original| = {np.abs(ref - Wo[n]).max():.3e})")
    ok_all &= d < 1e-6

# functional equivalence on recorded states
tgd = np.load("/data/target_rollouts.npz")
Wtest = {n: (new[n] if n in new else Wo[n]) for n in NAMES}
obs = tgd["obs"].reshape(-1, 64)
d_out = np.abs(policy_forward(Wtest, obs)[-1] - policy_forward(current_weights(), obs)[-1]).max()
print("max output difference recomputed vs currently saved edit on all target states:", d_out)

if ok_all and d_out < 1e-4:
    for n, arr in new.items():
        save_edit(n, arr)
    os.makedirs("/work/best_final", exist_ok=True)
    for f in os.listdir("/work/edited"):
        shutil.copy(os.path.join("/work/edited", f), os.path.join("/work/best_final", f))
    print("re-saved self-contained edit; edited():", edited())
else:
    print("recomputation differs from best_3 -> keeping the existing saved edit unchanged")

note = """

## RUNS 83-88: last checks
- Target ep 11 is the 8th stall failure (handle 1.105 at q1 0.89, original a1 +0.23 -> edited +0.69); its training twin fails differently (poor engagement, hand 3-4 cm off, handle 0.78).
- Two-state model for all 8 stall episodes (run 86): final handle original 1.03-1.16 (mean 1.094) | row1 x2.5 1.14-1.30 (1.207) | submitted x3 1.15-1.31 (1.221).
  At release 1.2: 6 of 8 converted (eps 5, 14 at ~1.15 = most rotated doors). Sensitive: threshold +0.1 -> 2 of 8; -0.1 -> 8 of 8.
- Model check on uncalibrated data (run 87): stall episodes' handle rate = 0.2*(a1-0.45) within ~0.01 rad/s for theta 0.8-1.15 and a1 0.55-0.99.
  Target successes at full push: rate 0.14-0.17 rad/s (theta 0.6-1.05) rising to 0.24-0.29 (1.10-1.20) -> load eases near release; constant threshold is conservative.
  Full-push handle rate: train 0.26-0.46, target successes 0.14-0.29, target stall placements 0.11-0.12 rad/s.
- Run 88: edit recomputed from the original weights in one block (b0 += (s-1)*W0[:,c]*mean_c/std_c per scaled column) and compared with /work/best_3.
- SUBMITTED: W2,b2 row 1 x3 ; W0 col 43 (joint_acc[1]) x1/3 ; W0 cols 39, 41 (joint_vel[4], joint_vel[6]) x0.65 ; b0 corrections. Predicted target success ~0.80-0.85.
"""
with open("/work/notes.md", "a") as f:
    f.write(note)
print("notes updated")
```