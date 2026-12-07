HYPOTHESIS: The target carton is shorter (top about 5.7 cm above its origin instead of 7.5 cm), and the policy's timed, height-blind finger closing during the dive therefore meets the carton's top edge instead of its sides, so the carton is pinched, tipped or gripped too high and lost.

The current /work/edited is exactly best_2, the size-aware close gate C3: h0 unit 229 rewritten as the gate reading, h1 unit 190 as the gate, W2 column 190 as its output, with the old contributions of both units folded into b1 and b2. So the submission state is known and intact. What I lost in the restart is the definition of the roll-aware variants R2 and R3 from run 80. I will list the remaining kernel variables and try to recover the source of the candidate-building functions, so I can judge whether R3 is better justified than C3 or just an extra tuned parameter. If the sources cannot be recovered, I will keep C3 and use the remaining runs on robustness checks only.

```python
import inspect
g=[k for k in globals().keys() if not k.startswith('_')]
print(g[200:])
for fn in ['cand_C','cand_R','cand_R2','cand_R3','make_gate','gate_edit','build_gate','cand_C3','cand_roll']:
    if fn in globals():
        try:
            print('=====',fn); print(inspect.getsource(globals()[fn]))
        except Exception as ex:
            print('no source for',fn,ex)
```