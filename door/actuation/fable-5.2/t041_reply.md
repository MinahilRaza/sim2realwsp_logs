HYPOTHESIS: The target environment delays every action by 2 control steps and uses a weaker joint tracking gain (kp about 30 instead of 50), so the arm delivers about 60% of the force per unit action and the handle turn stalls short of unlatching on strongly rotated doors, while the delayed rate-feedback loops on the wrist oscillate.

The last run showed that the handle angle reached when joint 1 arrives at 0.7 rad falls linearly with the door-rotation proxy (correlation -0.93), and that all 7 target-specific failures sit below the 1.03 rad needed. With the estimated force gain of 1.23 from the saved edit, the model predicts 99% of the 100 recorded placements clear that threshold, against 65% with no edit. That supports the saved edit, but the prediction rests on a model, so I want a direct check on recorded states.

I will now confirm that the kernel state and `/work/edited` still match `/work/best_1`. Then I will run forward passes on the recorded stalled states of the 7 failing target episodes and compare the original and edited actions on joints 0-3. The hypothesis is confirmed if the edited policy commands clearly more on the unsaturated joints 0, 2 and 3 in those stalled states, in the same direction as before. It is undermined if the actions there barely change or flip sign.

```python
import numpy as np, os, filecmp

# 1. state of the saved edit
print("edited():", edited())
for f in sorted(os.listdir('/work/edited')):
    same = os.path.exists('/work/best_1/'+f) and filecmp.cmp('/work/edited/'+f, '/work/best_1/'+f, shallow=False)
    print("  ", f, "identical to best_1:", same)

W_orig = {n: load_original(n) for n in NAMES}
W_edit = current_weights()
for n in NAMES:
    d = np.abs(W_edit[n] - W_orig[n]).max()
    print(f"  {n:10s} max abs change {d:.4g}")

# 2. what was changed, as ratios
r2 = np.linalg.norm(W_edit['W2'], axis=1) / np.linalg.norm(W_orig['W2'], axis=1)
print("W2 row norm ratio per action channel:", np.round(r2, 3))
print("b2 ratio:", np.round(W_edit['b2'] / W_orig['b2'], 3))
jv = OBS_FIELDS['joint_vel']
cols = np.arange(64)[jv]
rc = np.linalg.norm(W_edit['W0'][:, cols], axis=0) / np.linalg.norm(W_orig['W0'][:, cols], axis=0)
print("W0 joint_vel column norm ratio (joints 0..6):", np.round(rc, 3))

# 3. stalled states of the target failures
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
obs_t, act_t, suc_t = tg['obs'], tg['actions'], tg['success'].astype(bool)
suc_tr20 = tr['success'][:20].astype(bool)
fail_specific = [i for i in range(20) if (not suc_t[i]) and suc_tr20[i]]
print("target-specific failures:", fail_specific)

print("\nstalled phase (steps 300-499) of each target-specific failure: mean action on joints 0-3")
print(" ep | handle  hinge | orig a0..a3                 | edited a0..a3               | sat frac orig/edit (|a|>=1, j0-3)")
for i in fail_specific:
    o = obs_t[i, 300:500]
    ao = np.clip(policy_act(W_orig, o), -1, 1)[:, :4]
    ae = np.clip(policy_act(W_edit, o), -1, 1)[:, :4]
    print(f" {i:2d} | {o[:,13].mean():.3f}  {o[:,6].mean():.3f} | {np.round(ao.mean(0),2)} | {np.round(ae.mean(0),2)} | "
          f"{np.round((np.abs(ao)>=1).mean(0),2)} / {np.round((np.abs(ae)>=1).mean(0),2)}")
```