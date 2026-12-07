HYPOTHESIS: The target carton is about 3.7 cm shorter, with its top near 0.925 m. The policy's descent and close trigger are keyed to absolute hand height and arm configuration rather than to the carton's observed height, so it closes too high (on the gable top or on air).

The last run failed for a mechanical reason: indexing the lazily loaded npz inside a loop re-read the whole obs array on every access and ran out of memory. I'll load all arrays into plain numpy dicts once and repeat the same counterfactual test. It perturbs the carton height (absolute and relative fields, or each alone) and the hand-height input around the first closure in training episodes, and compares the change in commanded vertical motion and gripper action. The prediction is that carton-height perturbations barely move the descent or close decision, while hand-height inputs matter.

```python
TR={k:tr[k] for k in tr.files}; TG={k:tg[k] for k in tg.files}
tr=TR; tg=TG
import gc; gc.collect()
wtr=windows(tr)
O=tr['obs'][wtr[:,0],wtr[:,1]]
for dz in [-0.0184, -0.037, +0.0184]:
    summarize(O, shift_milk_z(O,dz), f'milk z {dz:+.4f} abs+rel')
    summarize(O, shift_milk_z(O,dz,abs_=False), f'milk z {dz:+.4f} rel only')
    summarize(O, shift_milk_z(O,dz,rel=False), f'milk z {dz:+.4f} abs only')
for dz in [0.0184, 0.037]:
    O2=O.copy(); O2[:,51]+=dz; summarize(O,O2,f'eef z {dz:+.4f} only')
```