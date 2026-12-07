HYPOTHESIS: The target carton is about 3.8 cm shorter, and the policy's anticipatory close fires at the training hand height. In the target the fingers therefore clamp on the gable top, at hand-minus-top heights above about −1.5 cm.

The recovered parameters are:
- WA2: height gate with s0 = −1.0 cm.
- WA2b: height gate with s0 = −1.5 cm; this is the "A2 s0=-0.015" from the last run.
- WB: contact-only latch with fw0 = 6 cm finger width and K = 2.2.
- All gates switch off once the carton is out of the start bin (y > 0).

To choose s0 on physical grounds I need the timing chain from the recorded data. That means the hand height relative to the carton top (s) at close onset and at clamp, the steps between them, and the descent speed, in training and in target, split by success and failure. The gate must release before the hand is stopped by the palm (s ≈ −3.8 cm if the palm is about 3.8 cm above the grip site). It must also release late enough that the clamp lands below the gable (s ≲ −1.9 cm, where target successes start). I will print the stored clamp tables to get these numbers.

```python
pd.set_option('display.width',200); pd.set_option('display.max_columns',30)
print(cltr.columns.tolist()); print(cltg.columns.tolist())
print(cltg.round(4).to_string())
print(cltr.describe().round(4).to_string())
```