The signed selection works on the push, not on the reach. At thr 0 and s=2 (68 units), the target turn-phase mean becomes (0.96, 0.93, 0.87, 0.85, …), close to the training pattern (0.81, 0.94, 0.66, 0.80, …). It is also more consistent across episodes than the global gain (worst-episode L1 1.37 against 1.72). But the training reach still changes by 0.20, because those units' reach contribution is negative (reach-direction), not zero, and scaling amplifies it. I'll tighten the criterion to units whose reach projection is about zero (|c_reach| below a small threshold) while their turn and pull projections are positive. Then the reach should be nearly untouched.

```python
res=[]
for creach_tol in [0.003,0.006,0.01]:
    for thr in [0.003,0.006]:
        S = (c_turn>thr) & (c_pull>thr) & (np.abs(c_reach)<creach_tol)
        res.append((creach_tol,thr,S.sum(), c_reach[S].sum(), c_turn[S].sum(), c_pull[S].sum()))
print(pd.DataFrame(res,columns=['reach_tol','thr','n','proj_reach','proj_turn','proj_pull']).round(2).to_string())
for creach_tol,thr in [(0.006,0.003),(0.01,0.003),(0.01,0.006)]:
    S = (c_turn>thr) & (c_pull>thr) & (np.abs(c_reach)<creach_tol)
    for s in [3.0,5.0]:
        eval_cand(make_unit_sel(S,s), f'tol{creach_tol} thr{thr} n{S.sum()} s{s}')
```