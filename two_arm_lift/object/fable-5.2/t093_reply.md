HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m, handles 2.8 cm higher and 1.4 cm further out), so the policy's fixed-timing shoulder descent lands the open gripper on the rim/bar top before it is horizontally aligned (stall), and its absolute hold height leaves the taller pot's bottom too close to the 10 cm threshold; a residual weak bin (robot1, yaw ≥ 40°) comes from the wider body under its outer finger.

The size sweep shows graceful behaviour rather than a fix tuned to one size. Both-clean under `best_2` is 0.65 at 0 mm growth (training pot; original 0.66), 0.67 at 7 mm (original 0.41), 0.65 at 14 mm (original 0.12) and 0.38 at 21 mm (original 0.01), with the size signal s scaling 0, 0.5, 1.0, 1.5 as intended. The one thing that gives me pause is that `best_1` (r1 gamma 1.97) holds up better for robot1 on larger pots (0.62 vs 0.55 at 21 mm, 0.31 vs 0.22 at 28 mm), while the two are equal at the target size. Gamma 1.97 came from a stated calibration rule (median early shoulder drive), whereas I cannot recall the rule behind 1.41. I will look at the surviving variables that appear to hold that rule (`g1_rule`, `target_level`, `g1a`, `g1b`, `g1s`, `timing`, `descent_times`) before choosing between them on principle rather than on a score.

```python
import numpy as np
def _brief(name):
    if name not in globals():
        print(name, ': missing'); return
    v = globals()[name]
    if callable(v):
        try: print(f'{name} function:\n{_insp.getsource(v)[:1500]}')
        except Exception as ex_: print(name, 'callable, no source')
    elif isinstance(v, np.ndarray):
        print(name, 'array', v.shape, v.dtype, np.round(v.astype(float), 3) if v.size <= 24 else f'min {np.nanmin(v):.3f} med {np.nanmedian(v):.3f} max {np.nanmax(v):.3f}')
    elif isinstance(v, dict):
        print(name, 'dict:', {k: (np.round(x, 3).tolist() if isinstance(x, (float, np.floating)) or (isinstance(x, np.ndarray) and x.size <= 8) else type(x).__name__) for k, x in list(v.items())[:14]})
    else:
        print(name, type(v).__name__, repr(v)[:600])
for nme in ['g1_rule', 'target_level', 'g1a', 'g1b', 'g1s', 'g0a', 'g0b', 'g0s', 'g1_neg', 'timing', 'descent_times', 'med_early', 'gsh', 'gam', 'G_FINAL', 'gamB', 'g_tcal', 'KAPPA', 'mult', 'want', 'score', 'cases', 'wins', 'wins2', 'hold_stats', 'late_cmds', 'user_vars']:
    _brief(nme)
```