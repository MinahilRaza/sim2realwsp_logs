HYPOTHESIS: The target gripper ramps about 3x slower in both directions. In the original policy the slowly closing fingers read as stalled, so the arm lifts too early and misses the grasp. When a grasp does happen, the longer closing lets the hand descend further and grip low, and low grips release late.

The kernel still holds my earlier helpers: an FK model, jac_batch, dz_from_out and intended. I can use them to turn arm actions into predicted eef motion without refitting. Before using them I need their signatures and logic, so I don't misuse them. Then I will compare the predicted per-step descent during target closing steps, original versus Fix A. I will set it against the total descent seen during training closures. If Fix A roughly triples the total descent during the slow closure, it needs a counterpart that limits the descent. If the descent stays modest, Fix A alone is acceptable.

```python
import inspect
for fn in [dz_from_out, jac_batch, intended, fk_batch, make_qvel_scaled, onset_stats, change_stats]:
    try:
        print(inspect.getsource(fn)[:1500]); print('-----')
    except Exception as ex:
        print(fn.__name__, 'no source', ex, inspect.signature(fn))
```