HYPOTHESIS: The target carton is about 3.7 cm shorter, with its centre 1.85 cm lower. The policy closes its gripper at the absolute hand height it learned for the 16 cm carton, which is at or above the short carton's top, so it grasps air or tips the carton.

The recovered build_edit implements a pure input remap: perceive the hand Delta higher, the carton centre s higher, and the carton-to-hand vector shifted accordingly. The hand shift covers eef z plus a joint-space shift along the mean "hand up" direction, with exact cos/sin rotation. WE is one instance of it, changing only W0 and b0. Physically, Delta = 0.037 is the drop in the carton top and s = 0.0185 the drop in the carton centre. That mapping makes the target scene look like the training scene relative to the carton top, so grasp and place heights both line up. Next I will confirm that WE equals build_edit(0.037, 0.0185) and recover the run 80 evaluation code, so I can run sensitivity sweeps and post-grasp checks before saving.

```python
for s_try in [0.0, 0.0185, 0.037*0.5, 0.0175, 0.019]:
    Wt,_ = build_edit(0.037, s_try)
    print('s', s_try, 'max diff vs WE b0', float(np.abs(Wt['b0']-WE['b0']).max()), 'W0', float(np.abs(Wt['W0']-WE['W0']).max()))
for fn in ['fdepth','summarize','closure_stats','grasp_depth','to_target_world','dq_up']:
    try:
        src = inspect.getsource(globals()[fn]); print(f"==== {fn}"); print(src[:1800])
    except Exception as ex:
        print(fn, 'NO SOURCE', ex)
```