HYPOTHESIS: The target environment delays every action by 2 control steps and uses a weaker joint tracking gain (kp about 30 instead of 50); the handle turn is force-limited while joint 1 advances at near free speed, so on rotated doors joint 1 reaches about 0.8 rad (where the policy stops pushing) before the handle reaches the 1.2 rad that releases the latch.

The kernel still holds the helpers from the earlier runs, including the validated forward kinematics (`fk_flange`, `tool`), a geometric Jacobian (`geo_jac`), handle-tangent estimators (`handle_tangents`, `local_tangent`) and load estimators (`joint_loads`, `tangent_efficiency`, `loaded`, `delivered`). Before reusing them I need their exact signatures and what they return, because I no longer have the code in front of me. I will print their signatures and, where available, their source. Nothing is being tested in this run; it is a look-up so that the next run's force-budget analysis uses the helpers correctly.

```python
import inspect
for name in ['geo_jac', 'handle_tangents', 'local_tangent', 'joint_loads', 'tangent_efficiency', 'eff_window',
             'loaded', 'delivered', 'handle_at_q1', 'fk_flange', 'decompose', 'turn_regression', 'stall_regression']:
    fn = globals()[name]
    try:
        src = inspect.getsource(fn)
    except Exception as ex:
        src = f"<no source: {ex}>  signature: {inspect.signature(fn)}  doc: {fn.__doc__}"
    print("=" * 30, name)
    print(src[:1500])
```