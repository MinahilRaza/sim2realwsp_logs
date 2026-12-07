HYPOTHESIS: the target environment adds observation noise (~3 mm std per step, possibly with a bias) to the handle position, so handle_pos and handle_to_eef_pos jitter; the policy, which relies on these inputs for fine alignment with the lever, becomes slower/less reliable at grasping and turning the handle.

The handle-to-door offset in the target jitters step-to-step (std ≈ 3 mm per axis, consecutive-step differences ≈ 3 mm) whereas in training it is exactly constant before contact; the mean offset also appears shifted (e.g. x ≈ 0.068 vs 0.0585 in ep 0). In train ep 0 the handle is already turned (z offset −0.09) by step 100, while in target ep 0 it is not. I will now quantify the noise precisely: mean bias and std of the handle offset relative to training over the pre-contact phase, the distribution shape, and check whether other channels (door_pos, hinge_qpos, handle_qpos, eef_pos, joint_pos) are also noisy in the target — e.g. by looking at second differences, which should be tiny for smooth physical signals.

```python
def rough(x):  # std of second differences along time, per channel
    return np.diff(x, n=2, axis=1).std(axis=(0,1))
r_tr = rough(tr['obs'][:20, :60]); r_tg = rough(tg['obs'][:, :60])
for k,s in F.items():
    print(f"{k:18s} train {r_tr[s]}  target {r_tg[s]}")
# bias of handle offset, pre-contact (first 40 steps)
bias = (off_tg[:,:40].mean(axis=1) - off_tr[:,:40].mean(axis=1))
print("per-episode mean bias of handle offset (target - train), first 40 steps:\n", bias)
print("mean bias", bias.mean(axis=0), "std of per-episode bias", bias.std(axis=0))
```