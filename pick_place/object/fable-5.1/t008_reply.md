HYPOTHESIS: The target carton is ~3.7 cm shorter (centre z 0.862 vs 0.881); the carton-height cue barely registers in the normalised inputs and the policy's descent depth and closing time are tied to the absolute hand configuration, so the hand stops ~1.5-2 cm too high relative to the shorter carton and closes on its top edge or on air.

The error came from re-reading the npz lazily inside a list comprehension (each `tr['obs']` access decompresses the whole array again, exhausting memory); I will cache all arrays in plain numpy variables once and then rerun the same sensitivity analysis. The analysis itself is unchanged: compare the commanded vertical hand displacement and gripper command on recorded approach-phase observations under target-like shifts of milk z / rel z versus shifts of eef z.

```python
TR = {k: tr[k] for k in ['obs','actions','rewards','phases','phase_first_step','success','seed']}
TG = {k: tg[k] for k in ['obs','actions','rewards','phases','phase_first_step','success','seed']}
O = np.stack([TR['obs'][e,t] for e,t in rows]); A = np.stack([TR['actions'][e,t] for e,t in rows])
d0, a0 = disp_for(O)
print(f'baseline: mean cmd dz per step {d0[:,2].mean()*1000:.2f} mm, mean grip a7 {a0[:,7].mean():.3f}')
for k, Op in variants.items():
    d, a = disp_for(Op)
    print(f'{k:20s}: delta cmd dz mean {1000*(d[:,2]-d0[:,2]).mean():+.3f} mm/step (median {1000*np.median(d[:,2]-d0[:,2]):+.3f}), delta dx {1000*(d[:,0]-d0[:,0]).mean():+.3f}, dy {1000*(d[:,1]-d0[:,1]).mean():+.3f}, delta a7 mean {(a[:,7]-a0[:,7]).mean():+.3f}')
```