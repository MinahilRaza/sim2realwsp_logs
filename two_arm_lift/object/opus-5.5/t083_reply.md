HYPOTHESIS: The target pot is about 20% larger and heavier, with handles 2.8 cm higher and 1.4 cm further out. The gripper starts above the pot interior and descends along a mostly fixed path while moving outward, so in the target its inner finger lands on the raised rim or wedges on the bar. The hold set point also leaves the pot only marginally above the 10 cm threshold.

The kernel still has all tools. `perceive_ideal` shows the "ideal perceived translation" is a pure absolute shift, with gripper-to-handle offsets unchanged. That explains why it barely changed the approach: the descent is driven by relative distance and feedforward timing, not by absolute height. E1 therefore mainly targets the hold height. To fix the approach I need the gated-clearance machinery (`make_clearance_tf`, `make_gate_tf_pre`, `surrogate_pre`) and the wedge predictor (`wedge_prob`). I'll print those sources together with the E1 helpers (`planar_dq`, `perceive_affine`, `fold_into_W0`) so I can evaluate candidates consistently. This step only gathers information.

```python
for fn_name in ['planar_dq','perceive_affine','affine_raw','fold_into_W0','make_clearance_tf','make_gate_tf_pre','surrogate_pre','summarize4','wedge_prob','approach_metrics']:
    if fn_name in globals():
        try:
            src = inspect.getsource(globals()[fn_name])
            print('=====', fn_name, len(src)); print(src[:1300])
        except Exception as ex:
            print(fn_name, 'no source', ex)
```