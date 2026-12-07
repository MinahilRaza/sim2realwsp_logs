HYPOTHESIS: robot0's gripper in the target environment actuates at about 0.53× the training speed, so the policy's trained arm schedule lifts before robot0's fingers have closed. The resulting slipping or off-centre grasp is what makes episodes fail.

/work/edited is identical to best_3. The only changes are W2[7, 17/31/202] and b2[7], so only robot0's gripper command is touched. The kernel still holds all earlier helpers (sim_gripper, proxies, lead_eval, yaw_of, full_eval, …). To check the positive-yaw lateness from run 79 without recoding, I need their exact definitions. I will print the source of the evaluation helpers. Then I will measure, per training episode, two quantities against relative yaw: the offset the edit adds in the steps just before close onset, and the lead physically required. If the offset is smaller at positive yaw, the gate is weak there and could be improved. If the offset is fine but the required lead is larger, the trained margin is simply shorter there.

```python
import inspect
for fn in ['sim_gripper','t_closed_sim','proxies','yaw_of','lead_eval','offset','two_term']:
    try:
        src = inspect.getsource(globals()[fn]); print(src[:1400]); print('-----')
    except Exception as ex:
        print(fn, 'ERR', ex)
```