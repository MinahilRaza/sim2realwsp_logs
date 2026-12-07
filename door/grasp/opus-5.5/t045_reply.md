HYPOTHESIS: The weaker target fingers cause the approach jams (ep5/7/16/9): the policy keeps pushing toward the handle because it reads aperture only from finger 2. ep14 still needs a correctly-sourced comparison.

That output has a bug of my own. The "TRAIN ep14" rows show exactly the target states (q1 = 0.032 at t60, the target value from run 41, versus 0.0368 in training). My run-41 loop `for name,O,A,eps in ...` overwrote the global `O` (training observations, used by `side_report`) and `A` with the target arrays. The recorded-action comparison above is therefore meaningless for "train". I will restore `O = Otr` and `A = Atr` explicitly, check that `Ot` is still the target data and that `ph_tr` matches `phase_labels(Otr)`, and then redo the train-ep14 trace. If the restored train trace shows the handle at local y ≈ +0.031 with d ≈ 2 cm by t60, while the target reaches the same local y but stalls at d = 3.4 cm, then the target stall is in the approach/depth (x/z) direction rather than lateral.

```python
O = Otr; A = Atr   # restore globals overwritten by the loop in run 41
print('Ot is target obs:', np.array_equal(Ot, Otg), '| ph_tr consistent:', np.array_equal(ph_tr, phase_labels(Otr)),
      '| ph_tg consistent:', np.array_equal(ph_tg, phase_labels(Otg)))
ts = list(range(36, 131, 6))
print('TRAIN ep14 (recorded actions, correct obs)'); trace_push(Otr, Atr, 14, ts)
print('TARGET ep14 (recorded) already shown; key diffs at same t:')
for t in [48,60,72,90,108,126]:
    lt,_ = to_local(Otr,14,t); lg,_ = to_local(Otg,14,t)
    print(f'  t{t}: train loc {np.round(lt,3)} q {np.round(Otr[14,t,60:62],3)} | target loc {np.round(lg,3)} q {np.round(Otg[14,t,60:62],3)}')
```