HYPOTHESIS: The target carton is about 3.8 cm shorter, and the policy closes the gripper at the hand height it learned in training. In the target that means the fingers often clamp on the gable top instead of the body.

The kernel state survived: candidate edits WP, WA, WA2, WA2b and WB exist, along with their builders (build_P, build_gateA, build_gate2) and the evaluation helpers (flips_report, close_table, and others). Before going further I need to see exactly what each builder does, since the notes don't describe them. I will print their source code and the rest of the variable list. This tells me which fix-A and fix-B variants exist and what the "P" (perception) edit shifted.

```python
import inspect
rest = sorted(k for k,v in globals().items() if not k.startswith('_') and not isinstance(v, types.ModuleType))
print([k for k in rest if k > 'policy_act'])
for fn in ['build_P','build_gateA','build_gate2','flips_report','gate_terms','intended','first_close']:
    try:
        print('=====', fn); print(inspect.getsource(globals()[fn]))
    except Exception as ex:
        print(fn, 'no source', ex)
```