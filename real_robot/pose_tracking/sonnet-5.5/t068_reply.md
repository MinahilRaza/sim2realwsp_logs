HYPOTHESIS: The failure is a limit cycle from the policy's instantaneous velocity feedback meeting about 50 ms of extra arm lag; the smaller remaining misses are static aiming errors with the body frozen.

The mismatch is rounding only. The original tensors are float64 and I had rounded the new W0 and b0 to float32 before saving, so entries differ by at most 1.5e-8, and the six other tensors are identical. To leave no ambiguity between what the code computes and what is submitted, I will re-save both tensors in float64. I will then confirm bit-for-bit equality, refresh the backup and rerun the headline evaluation on the files read back from disk.

```python
save_edit('W0', rebuilt['W0']); save_edit('b0', rebuilt['b0'])
import shutil
shutil.copytree('/work/edited','/work/best_1', dirs_exist_ok=True)
final_disk = {n: load(n) for n in NAMES}
print('disk == rebuild (bitwise):', all(np.array_equal(final_disk[n], rebuilt[n]) for n in NAMES), '| edited', edited(), '| finite', all(np.isfinite(final_disk[n]).all() for n in NAMES), '| shapes ok', all(final_disk[n].shape==tuple(SHAPES[n]) for n in NAMES))
ev(final_disk, 'FINAL from disk')
S,C,Dm=chain_eval(final_disk,'tg',goals_seq,starts); S2,C2,_=chain_eval(final_disk,'trn',goals_seq,starts)
print('new-goal chains: target-surr', int(S.sum()), '/150, train-surr', int(S2.sum()), '/150')
cur=final_disk
for name,ini in [('reset pose',ini_reset),('random pose+vel',ini_fast)]:
    o,s,st,vmax,c=run_case(cur,ini,'tg'); print(name, 'target-surr', int(s.sum()), '/', len(s))
open('/work/notes.md','a').write('- Run 66: re-saved W0,b0 in float64; disk == rebuild bitwise. This is the submission.\n')
```