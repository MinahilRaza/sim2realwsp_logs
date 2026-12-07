HYPOTHESIS: The target cube is larger (half side ~2.4–2.5 cm vs 2.0–2.2 cm) and heavier, so (1) the policy's untrained response to the wider/asymmetric finger readings plus impedance sag lets the held cube drift below the 4 cm threshold, and (2) the policy's lateral descent offset along the finger axis makes fingers land on top of the bigger cube in some approaches.

The kernel still holds all helpers from the earlier session (build, perceive_lower, antisym_fingers, Jp, hover_stats, phase_report, empty_closed_states, finger_axis, coll...), and /work/edited is identical to /work/best_1 (A+B+D combined, max |ΔW0| 0.27). Before deciding on a collision fix I want to recover exactly what these helpers compute (their signatures/docstrings) and the main data arrays (O/A/E for train, target), so that further checks use the same definitions as the notes. I will try to print sources of the key helper functions; if source isn't available, I'll print signatures and re-derive what I need.

```python
import inspect
for fn in ['build','perceive_lower','perceive_lower_dir','antisym_fingers','hover_stats','phase_report','empty_closed_states','partial_states','finger_axis','grasp_onset','coll','cf','chk','eq_height','lift_vec','dvz']:
    obj = globals().get(fn)
    if callable(obj):
        try:
            src = inspect.getsource(obj)
            print('----', fn); print(src[:1200])
        except Exception as ex:
            print('----', fn, 'no source:', inspect.signature(obj))
    else:
        print('----', fn, type(obj), getattr(obj,'shape',None))
```