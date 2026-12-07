HYPOTHESIS: The target pot is scaled 1.2x, so its handle bars sit 2.8 cm higher and 1.4 cm farther out. The policy's saturated feedforward approach has no height feedback relative to the handle. Arms therefore end up stuck radially inward of the bar, mostly with a finger on top of the bar, with the policy pushing down harder than outward. A secondary effect: it holds the pot about 2.8 cm lower than in training.

E6's amplitude sits in the middle of a safe range:

| Drive scale | Robot0 stall out/down | Robot1 stall out/down | Aligned bins (hover safety) |
|---|---|---|---|
| 0.75× | 1.7 | 3.8 | all still descend |
| 1.0× (E6 as saved) | 2.5 | downward push cancelled (z +1.8) | all descend |
| 1.25× | — | — | one sparse robot0 bin (2.0-2.5 cm, 33 states) reaches +1 mm/step, a marginal hover risk |

So E6 tolerates about ±25% error in the assumed contact or actuation strength before either benefit or safety degrades, and I'll submit it unchanged.

This last run only confirms that the submitted tensors in /work/edited equal E6 and differ from the original only in the intended units. It then records the sensitivity result and the final summary in the notes. I expect the changed W0 rows to be exactly units 7, 124, 20, 223 and 41; W1 changes to be confined to rows 150, 71 and 224 plus mean-ablation adjustments in those columns; and W2 changes to be confined to columns 150, 71 and 224 plus the b2 offsets.

```python
cw_ = current_weights()
print('submitted == E6:', all(np.array_equal(cw_[k_], WE6[k_].astype(cw_[k_].dtype)) for k_ in NAMES))
dW0 = np.where(np.abs(cw_['W0']-orig['W0']).max(1)>0)[0]; print('W0 rows changed:', dW0.tolist(), '| b0 changed:', np.where(cw_['b0']!=orig['b0'])[0].tolist())
dW1r = np.where(np.abs(cw_['W1']-orig['W1']).max(1)>0)[0]; dW1c = np.where(np.abs(cw_['W1']-orig['W1']).max(0)>0)[0]
print('W1 rows changed:', dW1r.tolist(), '| W1 cols changed:', dW1c.tolist(), '| b1 changed count:', int((cw_['b1']!=orig['b1']).sum()))
print('W2 cols changed:', np.where(np.abs(cw_['W2']-orig['W2']).max(0)>0)[0].tolist(), '| b2 changed:', np.where(cw_['b2']!=orig['b2'])[0].tolist())
with open('/work/notes.md','a') as f_:
    f_.write("""
## Runs 115-117 FINAL
- E6 pre-grasp aligned (-1.5..1cm): still descends (TG r0 -9.2->-4.6, r1 -10.5->-2.9), grip intent unchanged; TR unchanged.
- Amplitude sensitivity: x0.75 stall out/down r0 1.7, r1 3.8, aligned all descend; x1.25 r0 aligned 2-2.5cm bin +1 (sparse) -> E6 x1.0 mid-range.
- SUBMITTED: E6 (/work/edited == /work/best_2). Built in runs 92 (fd_jac), 94 (stalled_mask), 95 (Osub), 98 (UPS), 103 (VE3), 105 (edit_band3, WB4), 112 (edit_band4, WE6), saved 115.
""")
print('notes updated')
```