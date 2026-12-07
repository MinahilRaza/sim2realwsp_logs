HYPOTHESIS: The target pot is scaled 1.2x, so its handles sit 2.8 cm higher. The policy's feedforward approach, which has almost no height feedback, lands the grippers on top of the bar or rim, where they stay stuck. It also holds the pot only about 12 cm up, close to the 10 cm threshold.

The candidate builders are still in the kernel: `cue`, `edit_perception`, `edit_drive`, the weight dicts WA/WB/WC, `report` and `eval_weights_model`. Run 80 suggested a problem with candidate B, the gated upward drive. On the 80 test states its commanded z (-0.0143) did not move toward the "intended" value (-0.0067) and was even slightly lower than the original (-0.0133). It also showed that about half of the arm actions there are saturated. Before deciding anything about B, I need to see exactly how these functions build their edits. I will print the source of the core builders and evaluators.

```python
import inspect
for fn in [cue, perceive_gated_lin, edit_perception, edit_drive]:
    try:
        src = inspect.getsource(fn)
        print(src[:2500]); print('-'*60)
    except Exception as ex:
        print(fn.__name__, 'no source', ex)
```