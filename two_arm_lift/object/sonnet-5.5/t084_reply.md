HYPOTHESIS: The target pot is scaled 1.2x, so its handles sit 2.8 cm higher. The policy's feedforward approach, which has almost no height feedback, lands the grippers on top of the bar or rim, where they stay stuck. It also holds the pot only about 12 cm up, close to the 10 cm threshold.

The builders are clear now:
- **A** adds the size cue (mean handle z minus pot z minus 6 cm) to the first-layer inputs. The network then perceives its joints 0-3 and eef z as lower by 2×cue. The cue is zero in training and +1.4 cm in the target, and it does not depend on yaw.
- **B** replaces h0#7 with a cue detector and h1#150 with a relay, and drives an upward joint direction through W2.

My notes say a perception shift barely changes the modelled descent. So A and B have so far been judged mainly on hold height (+1.0 and +2.1 cm). Their effect on the main failure, landing on top of the bar during the approach, still needs to be quantified. Next I will read the evaluation helpers (`report`, `eval_weights_model`, `run_paths3`, `cross_stats`, `p_stuck_binned`). Then I can score A, B and C by predicted stuck probability and hold height in both environments.

```python
for fn in [report, eval_weights_model, run_paths3, cross_stats, p_stuck_binned]:
    try:
        src = inspect.getsource(fn); print(src[:2200]); print('-'*60)
    except Exception as ex:
        print(fn.__name__, 'no source', ex)
```