HYPOTHESIS: The target arm controller is delayed by 2 steps and about half as stiff (kp ≈ 20-24). This breaks the policy's fast self-feedback: it reads its last applied command from joint_acc and joint_vel (acc + 18·vel ≈ 2.72·a[t-1] in training) and from gripper_qvel, and switches its joint and gripper commands on that read-back. In the target the read-back is stale (a[t-3]) and half as large, so the switching turns into slow 3-5-step blocks. The fingers swing and the hand stalls off-centre near the carton, which topples it or spoils the grasp.

The dither classification refines the picture. Strict period-2 dithering is mainly a post-placement phenomenon in training (86-95% of steps after place). During the approach and grasp it covers only about 5-20% of steps. There, the training commands switch irregularly every 1-2 steps; in the target ep. 2 they come in runs of 3-5 identical saturated values. So the issue is the timing of fast switching in general, not only the late dither. To choose a fix I want to know how the network is organised. Are the derivative inputs read by a dedicated set of first-layer units, which could be retuned separately, or are they mixed into all units, so that only global gain changes are possible? I'll compute, for each first-layer unit, the weight norm on the normalised derivative inputs (joint_acc, joint_vel, gripper_qvel) versus the position-like inputs, weighted by the typical spread of each input in the data, and show the distribution.

```python
x_all = normalize(obs_tr[:40].reshape(-1,64))
xstd = x_all.std(0)
W0o = W['W0']
der_idx = np.r_[OBS_FIELDS['joint_vel'].start:OBS_FIELDS['joint_vel'].stop, OBS_FIELDS['joint_acc'].start:OBS_FIELDS['joint_acc'].stop, 62, 63]
pos_idx = np.setdiff1d(np.arange(64), der_idx)
contrib = np.abs(W0o) * xstd[None,:]          # typical drive of each input into each unit
der_share = contrib[:, der_idx].sum(1) / contrib.sum(1)
print('typical input spread (normalized) acc', xstd[OBS_FIELDS['joint_acc']].round(2), 'vel', xstd[OBS_FIELDS['joint_vel']].round(2), 'gqvel', xstd[62:64].round(2))
print('share of derivative drive per unit: quantiles', np.percentile(der_share,[10,25,50,75,90]).round(2))
print('units with share > 0.6:', (der_share>0.6).sum(), ' > 0.4:', (der_share>0.4).sum(), ' < 0.2:', (der_share<0.2).sum())
# per-group share
for g in ['joint_vel','joint_acc','gripper_qvel','joint_pos','joint_pos_cos','joint_pos_sin','eef_pos','milk_to_eef_pos','gripper_qpos','milk_pos','eef_quat','eef_quat_site','milk_quat','milk_to_eef_quat']:
    sl = OBS_FIELDS[g]; print(f'{g:16s} mean share {(contrib[:, sl].sum(1)/contrib.sum(1)).mean():.3f}')
```