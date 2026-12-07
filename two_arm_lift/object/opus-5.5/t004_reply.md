HYPOTHESIS: The target pot is larger: its body half-size goes from about 0.07 to about 0.084 m (20% bigger), so the pot centre sits 1.4 cm higher, the handles 2.8 cm higher and 1.4 cm further out each. Inputs like handle z / pot z then shift far outside what the policy saw at the start of training episodes, and robot0 in particular fails to reach and grasp.

Step 0 shows a consistent geometric change across all 20 seeds. The pot centre is +0.014 m in z (0.870 → 0.884), both handles are +0.028 m in z, and the handle separation grows from 0.310 to 0.338 m with the midpoint unchanged. This fits a pot body half-size of 0.084 instead of 0.07 with handles at the top rim and the handle length unchanged. Next I'll look at the normalisation constants for the pot/handle fields and at the normalised step-0 inputs, to see how far the target inputs are, in standard deviations, from the training inputs. A large shift in clipped normalised z inputs would explain disrupted early behaviour. I'll also compare early-step action differences per arm to see which arm diverges first.

```python
mean, var = NORM['obs_mean'], NORM['obs_var']
print({k: (v if np.ndim(v)==0 else None) for k,v in NORM.items()})
std = np.sqrt(var + NORM['epsilon'])
for name in ['pot_pos','pot_quat','handle0_xpos','handle1_xpos','gripper0_to_handle0','gripper1_to_handle1','robot0_eef_pos','robot1_eef_pos']:
    sl = F[name]
    print(name, 'mean', mean[sl].round(4), 'std', std[sl].round(4))
xr = normalize(Ro[:,0]); xt = normalize(To[:,0])
dx = xt - xr
print('normalized diff step0 (mean over eps), nonzero dims:')
nz = np.where(np.abs(dx).max(0)>1e-3)[0]
print(nz, dx[:, nz].mean(0).round(2), np.abs(dx[:,nz]).max(0).round(2))
```