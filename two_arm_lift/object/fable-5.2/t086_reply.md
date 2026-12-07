HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m, handles 2.8 cm higher and 1.4 cm further out), so the policy's fixed-timing shoulder descent lands the open gripper on the rim/bar top before it is horizontally aligned (stall), and its absolute hold height leaves the taller pot's bottom too close to the 10 cm threshold.

The yaw split shows the residual structure clearly. With `best_2` on target, robot0 is clean in 0.72-1.00 of every yaw bin. Robot1 is clean in 0.69-1.00 of every bin except yaw above +40°, where it is 0.06 (15 of the 25 unclean r1 cases). There r1 still touches down at step 16, about 70 mm inside its handle site, so the delay does not act because its early shoulder drive is about 3.1 in that bin against a gamma of 1.41. My notes say a larger gamma does not help there either, which points to a horizontal-geometry problem in that bin rather than a timing one. I also see that training's own r0 clean share at steep positive yaw is 0.06 with the original weights, yet training succeeds there, so "unclean" is a conservative yardstick in training. Before deciding whether a horizontal input re-reading for robot1 is worth testing, I need the sources of the builders (`build_B`, `virt_stretch`, `free_rollout_freeze`) to see how B was constructed and how to plug an observation transform into the predictor. If a horizontal re-reading lifts the steep-yaw bin without hurting other bins or training, it becomes a candidate third component; otherwise I finalise with A+B.

```python
for nme in ['build_B', 'build_B_var', 'virt_stretch', 'stretch_params', 'virt_fn', 'free_rollout_freeze', 'virtual_const']:
    try:
        v_ = globals()[nme]
        if callable(v_):
            src_ = _insp.getsource(v_)
            print(f'===== {nme} ({len(src_)} chars) =====')
            print(src_[:2100])
        else:
            print(f'===== {nme} = {repr(v_)[:500]}')
    except Exception as ex_:
        print(nme, 'no source:', ex_)
```