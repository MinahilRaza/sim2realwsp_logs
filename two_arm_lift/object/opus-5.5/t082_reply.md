HYPOTHESIS: The target pot is about 20% larger and heavier, so its handles sit about 2.8 cm higher and 1.4 cm further out. The policy's mostly feedforward descent stops at a proprioceptively learned height, so the fingers wedge on the rim or bar, and the hold height is marginal.

The kernel state survived the restart, including the surrogate model tools, so I don't need to rebuild them. The variable listing was cut off before the most recent definitions, which include the E1 weight construction from run 80. I'll print the newest variable names and the source of the key functions (surrogate_t, summarize, the joint-shift rule and the weight-folding code). That tells me how to call them correctly when evaluating E1. Success here is simply getting readable signatures to build on.

```python
import inspect
names = [k for k in globals().keys() if not k.startswith('_') and k not in ('In','Out','exit','quit','get_ipython')]
print(names[-80:])
for fn_name in ['surrogate_t','summarize','summarize2','make_act_transform','perc_full']:
    if fn_name in globals():
        try:
            src = inspect.getsource(globals()[fn_name])
            print('=====', fn_name, len(src)); print(src[:1800])
        except Exception as ex:
            print(fn_name, 'no source', ex)
```