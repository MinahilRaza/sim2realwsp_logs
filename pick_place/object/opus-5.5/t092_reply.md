HYPOTHESIS: The target carton is about 3.7 cm shorter, with its centre 1.85 cm lower. The policy closes its gripper at the absolute hand height it learned for the 16 cm carton, which is at or above the short carton's top, so it grasps air or tips the carton.

The defaults are the same (0.037 / 0.0185), and surrogate2 feeds the transformed observation only to the policy, so remap_meandir and the F2m weight edit should behave the same. I will run both through the same surrogate, with the original weights plus remap_meandir as transform and with F2m weights. I will also measure the largest action difference along the simulated trajectories, not just on recorded frames. If the transform run gives 0.94 and the weight run 0.62, something in the transformed path differs, for example input clipping, rel-zero handling, or the cos/sin edit; the per-step action comparison will locate it. If both give 0.62, run 80's 0.94 came from a different setup and F2 at 3.7 cm is only a partial fix.

```python
for geom in ['target','train']:
    print('W_orig + remap_meandir', geom, surrogate_hd(W_orig, remap_meandir, geom))
    print('F2m weights           ', geom, surrogate_hd(W_F2m, None, geom))
# direct check on synthetic surrogate states: take Oo frames at many steps (already incl. train), plus remap path
Ox = Oo[:, 5:200].reshape(-1,64)
a1 = policy_act(W_orig, remap_meandir(Ox)); a2_ = policy_act(W_F2m, Ox)
print('train frames 5-200: max |da|', float(np.abs(a1-a2_).max()), 'mean', float(np.abs(a1-a2_).mean()))
xr = normalize(remap_meandir(Ox)); print('remapped clip frac', float((np.abs(xr)>=10-1e-6).mean()), 'cols clipped', np.unique(np.where(np.abs(xr)>=10-1e-6)[1]))
```