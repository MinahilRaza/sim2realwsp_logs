HYPOTHESIS: The target pot is about 20% larger and heavier, with handles 2.8 cm higher and 1.4 cm further out. The gripper starts above the pot interior and descends along a mostly feedforward path while moving outward, so its inner finger lands on the raised rim and wedges on the bar; the hold set point is also only marginally above the 10 cm threshold.

The sources confirm the tools: `fold_into_W0` folds an affine input transform exactly into W0/b0, and `planar_dq` gives the shoulder/elbow/wrist (j2/j4/j6) shift that lowers the perceived eef height by 2.8 cm. `wedge_prob` scores wedge risk from how low the fingers pass over the rim during the approach. `make_gate_tf_pre` is the gated-clearance idea that the notes rated as helpful. Before building on E1, I'll check what the surrogate core does and which initial-state sets exist. Then I'll run the baseline and E1 (WV) through the surrogate on the target initial states and compare wedge risk and approach metrics. If the approach barely changes, E1 is only a hold fix and I need a separate approach fix.

```python
print([ (n, globals()[n].shape) for n in ['O0_tg','O0_tr','O0','syn','Oall','Otg','Otr'] if n in globals() and hasattr(globals()[n],'shape')])
print(type(SURR), list(SURR.keys())[:20] if isinstance(SURR, dict) else None)
for fn_name in ['_surr_core','to_target_geom','clean_metric']:
    try:
        src = inspect.getsource(globals()[fn_name]); print('=====', fn_name, len(src)); print(src[:1500])
    except Exception as ex: print(fn_name, ex)
print(type(WV), list(WV.keys()) if isinstance(WV, dict) else None, DQV if 'DQV' in globals() else None)
```