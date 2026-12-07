HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo about half as stiff. The arm therefore moves at ~0.5–0.7× the training speed, and the policy, which reads its low joint_vel as "arriving", closes the gripper too early and above or off the carton, toppling it or pinching weakly.

The kernel survived, so all my probe functions and edit builders are still available. Before comparing variants I need their signatures, and ideally their source, so I call them correctly. I am interested in the calibrated first-closure probe (closure_probe / closure_summary), make_edit and add_qpos_predictor. Next I will compare vel-only against vel+predictor variants on both plants with the same probe. That tells me whether the predictor is what breaks closing on the train plant.

```python
import inspect
for f in ['make_edit','add_qpos_predictor','closure_probe','closure_summary','probe100','summ100','descent_rate_probe','rec_first_closure']:
    fobj = globals()[f]
    try:
        src = inspect.getsource(fobj)
        print('-----', f, '\n', src[:1200])
    except Exception as e:
        print('-----', f, inspect.signature(fobj), 'nosrc', e)
```