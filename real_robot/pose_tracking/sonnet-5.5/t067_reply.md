HYPOTHESIS: The failure is a limit cycle from the policy's instantaneous velocity feedback meeting about 50 ms of extra arm lag; the smaller remaining misses are static aiming errors with the body frozen.

The ablation shows the velocity part is what removes the failure (12 to 134 of 150 chained new goals; without it only 27/150), and the gain and aim parts add accuracy up to 150/150. One check did not pass: the file on disk is not bit-identical to my independent rebuild. I will find which tensors differ and by how much before accepting the submission. A difference at rounding level would be harmless, and anything larger would mean the saved weights are not what I tested.

```python
rebuilt = build_final(vel=0.5, gerr=1.3, k=0.03, kx=0.02, lp=True)
for n in NAMES:
    d = load(n); r = rebuilt[n]
    diff = np.abs(d.astype(np.float64) - r.astype(np.float64))
    print(n, 'disk dtype', d.dtype, 'orig dtype', load_original(n).dtype, 'rebuild dtype', r.dtype, '| exact after cast', np.array_equal(d, r.astype(d.dtype)), '| max abs diff', diff.max(), 'n differing', int((d != r.astype(d.dtype)).sum()))
print('disk vs FINAL (saved source):', {n: bool(np.array_equal(load(n), FINAL[n].astype(load(n).dtype))) for n in ['W0','b0']})
print('best_1 files', os.listdir('/work/best_1'), 'edited', os.listdir('/work/edited'))
```