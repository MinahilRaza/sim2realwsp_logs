HYPOTHESIS: the target environment adds noise and a systematic offset (~+1 cm world x) to the observed pot position (and hence handle positions and gripper-to-handle vectors), so the policy's reach/grasp targeting is off, mainly for robot0.

The target pot position jitters by several mm in all axes (including z) while the pot is physically at rest on the table in the first 30 steps, whereas in training it is exactly constant; a resting rigid pot cannot physically move like that, so this is an observation-level perturbation (noise plus bias) on pot_pos, propagated to the handle positions and the gripper-to-handle vectors. I will quantify it over the static phase (steps 0–15) of all 20 episodes: per-axis bias and std of the target−training pot_pos difference, its temporal autocorrelation (white noise vs random walk vs constant per-episode offset), and whether pot_quat and the handle-to-centre vectors are also perturbed. If the differences are a constant bias plus white noise with identical values on all five position fields, the hypothesis is confirmed and the fix should make the policy rely less on the noisy absolute pot inputs or compensate the bias.

```python
T=16
diffs = np.stack([tg['obs'][k][:T,0:3]-tr['obs'][s][:T,0:3] for k,s in enumerate(seeds)])  # [20,T,3]
print('overall bias', diffs.mean((0,1)).round(4), 'overall std', diffs.std((0,1)).round(4))
print('per-episode mean dx', diffs[:,:,0].mean(1).round(4))
print('per-episode std  dx', diffs[:,:,0].std(1).round(4))
# temporal autocorrelation lag1 of dx within episodes
ac = [np.corrcoef(diffs[k,:-1,0], diffs[k,1:,0])[0,1] for k in range(20)]
print('lag1 autocorr dx', np.round(ac,2))
# quat diff over time
qd = np.stack([tg['obs'][k][:T,3:7]-tr['obs'][s][:T,3:7] for k,s in enumerate(seeds)])
print('quat max abs diff', np.abs(qd).max())
# handle offsets relative to pot centre
h0 = np.stack([tg['obs'][k][:T,7:10]-tg['obs'][k][:T,0:3] for k in range(20)]); h0t = np.stack([tr['obs'][s][:T,7:10]-tr['obs'][s][:T,0:3] for s in seeds])
print('handle0 - pot diff target vs train max', np.abs(h0-h0t).max())
# gripper to handle consistency: handle0 - eef0 == grip0toh0 ?
chk = np.abs(tg['obs'][:, :, 7:10]-tg['obs'][:, :, 54:57]-tg['obs'][:, :, 13:16]).max()
print('target consistency handle0-eef0 vs g2h0', chk, ' train', np.abs(tr['obs'][:, :, 7:10]-tr['obs'][:, :, 54:57]-tr['obs'][:, :, 13:16]).max())
# robot states identical early?
rd = np.stack([tg['obs'][k][:5,19:69]-tr['obs'][s][:5,19:69] for k,s in enumerate(seeds)])
print('robot0 fields diff first 5 steps max', np.abs(rd).max(0).max(0).round(4))
```