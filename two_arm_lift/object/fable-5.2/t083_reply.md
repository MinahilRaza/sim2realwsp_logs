HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m, handles 2.8 cm higher and 1.4 cm further out), so the policy's fixed-timing shoulder descent lands the open gripper on the rim/bar top before it is horizontally aligned (stall), and its absolute hold height leaves the taller pot's bottom too close to the 10 cm threshold.

The submitted state is `W_final2` (= `best_2`): same B and same robot0 delay strength as `best_1` (gamma 3.03), but robot1's delay strength reduced from 1.97 to 1.41. I do not have the justification for that reduction in my notes, and a second pair (`g_final` = 2.64 / 1.22) also exists whose role I do not remember. I will read the source of the functions that built and scored these candidates (`make_AB`, `edit_shoulder_dir`, `eval_cand`, `audit`, `td_summary`) so I can re-score `best_1` against `best_2` with the same yardstick rather than guessing. If `best_2` holds up on both environments in the predictor, I keep it and record why. If the r1 reduction was an untested tweak, I will decide between the two from the re-scored numbers.

```python
import inspect as _insp
for nme in ['make_AB', 'edit_shoulder_dir', 'eval_cand', 'audit', 'td_summary']:
    try:
        src_ = _insp.getsource(globals()[nme])
        print(f'===== {nme} ({len(src_)} chars) =====')
        print(src_[:2300])
    except Exception as ex_:
        print(nme, 'no source:', ex_)
```