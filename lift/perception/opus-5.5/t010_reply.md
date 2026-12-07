HYPOTHESIS: The target environment reports the cube position with a constant bias b ≈ (+0.0098, −0.0009, 0) m plus white noise (~3 mm) on cube_pos and gripper_to_cube_pos; the dynamics are unchanged. The bias makes the policy place the gripper ~1 cm too far in +x, so it sometimes closes on the cube's edge and loses it. The noise adds jitter.

Run 9 showed identical joint dynamics in both environments: dq/da = 0.0025 per joint, R² ≈ 0.999. So reproducing the training-environment actions should reproduce training performance. The failed target episodes 0 and 10 grasp with the true cube centre 2.7 cm behind the gripper in x (finger opening 0.0098 vs the normal 0.021, i.e. an edge grasp). Across all held steps, the median true x-offset shifts from −0.0074 (train) to −0.0119 (target). Next I'll characterise the noise precisely (std, distribution shape, temporal correlation) from target steps 10–70, where the cube is at rest. I need that to build a faithful synthetic corruption of the 100 clean training rollouts for offline testing. I'll also verify that policy_forward reproduces the recorded actions exactly, so recorded clean observations give the intended actions. White Gaussian noise with ~3 mm std and lag-1 autocorrelation ≈ 0 would fit the hypothesis.

```python
W_orig = {n: load_original(n) for n in NAMES}
# verify the policy reproduces recorded actions
pa = policy_act(W_orig, tr['obs'][:5].reshape(-1,60)); print('max |pred-recorded| train', np.abs(pa-tr['actions'][:5].reshape(-1,8)).max())
pa = policy_act(W_orig, tg['obs'][:5].reshape(-1,60)); print('max |pred-recorded| target', np.abs(pa-tg['actions'][:5].reshape(-1,8)).max())
# noise estimate: target steps 10..70 (cube resting; eef still far) minus training-matched cube_pos (true position, unchanged physics)
seg = slice(10,70)
nz = o_tg[:,seg,cp]-o_tr[:,seg,cp] - np.array([0.0098,-0.0009,-0.0002])
d_eef = np.linalg.norm(o_tr[:,seg,g2c],axis=2); print('min dist eef-cube in seg (train)', d_eef.min().round(3))
print('noise std per axis', nz.reshape(-1,3).std(0).round(5), 'mean', nz.reshape(-1,3).mean(0).round(5))
from scipy.stats import kurtosis
print('excess kurtosis per axis', kurtosis(nz.reshape(-1,3),axis=0).round(2), '(gauss 0, uniform -1.2)')
print('max abs', np.abs(nz).max(axis=(0,1)).round(4))
lag1=[np.corrcoef(nz[:,:-1,k].ravel(), nz[:,1:,k].ravel())[0,1] for k in range(3)]; print('lag1 autocorr', np.round(lag1,3))
print('cross-axis corr\n', np.corrcoef(nz.reshape(-1,3).T).round(3))
print('clip_obs', NORM['clip_obs'], 'eps', NORM['epsilon'])
print('obs std (normaliser) cube_pos', np.sqrt(NORM['obs_var'][cp]).round(4), 'g2c', np.sqrt(NORM['obs_var'][g2c]).round(4), 'eef', np.sqrt(NORM['obs_var'][eef]).round(4))
```