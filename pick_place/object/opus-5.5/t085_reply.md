HYPOTHESIS: The target carton is about 3.7 cm shorter, with its centre 1.85 cm lower. The policy closes its gripper at the absolute hand height it learned for the 16 cm carton, which is at or above the short carton's top, so it grasps air or tips the carton.

The evaluator failed because the global CA, which synth_obs expects as a 7-vector of joint-acceleration gains, has since been overwritten by a (7,2) array from a later fit. Run 80 therefore probably used a different rollout function, perhaps trace, or a corrected acceleration model. Before rerunning, I will print the source of trace and the related helper functions, plus the contents of CA, ca and CV. That tells me which acceleration model the validated surrogate used, so my evaluator matches the one behind the 0.34 → 0.94 numbers.

```python
for fn in ['trace','g_fit','model_commit','commit_states','windows','cmd_disp','act']:
    try:
        src = inspect.getsource(globals()[fn]); print(f"==== {fn}"); print(src[:1500])
    except Exception as ex:
        print(fn, 'NO SOURCE', ex)
print('CA', np.round(CA,4)); print('ca', ca); print('CV', np.round(CV,4)); print('CQ', np.round(CQ,4)); print('kg',kg,'kv',kv,'GMAX',GMAX)
```