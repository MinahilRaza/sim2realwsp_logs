HYPOTHESIS: The target carton is about 3.7 cm shorter, with its centre 1.85 cm lower. The policy closes its gripper at the absolute hand height it learned for the 16 cm carton, which is at or above the short carton's top, so it grasps air or tips the carton.

The validated batched surrogate is the cell 60-61 family (surrogate/surrogate2). It uses a joint model with velocity state, so CQ, CV and CA are its current coefficients rather than stale ones. The cell-38 rollout I called is an older, incompatible version. The run 80 evaluator is surrogate_hd in cell 80, with tf and the remap functions (remap_meandir and the rest) from cells 76-80. I will print those sources so I can reuse them exactly, then reproduce the run 80 numbers and extend them with sensitivity and post-grasp checks.

```python
for k in ['surrogate_hd','tf','remap_meandir','remap_zonly','build_F2','tfF2','surr_grid','release_analysis2','release_clearance']:
    try:
        src = inspect.getsource(globals()[k]); print(f"==== {k}"); print(src[:2600] if k=='surrogate_hd' else src[:1100])
    except Exception as ex: print(k, 'NO SOURCE', ex)
```