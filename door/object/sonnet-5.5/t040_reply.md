HYPOTHESIS: The target handle has a much stronger return spring or resistance, which pushes the compliant arm back, so the policy's learned push falls well short and must be made stronger, ideally only after the handle is engaged so that the reach is not disturbed.

Run 20 showed that scaling the 68 units that push in turn and pull and have a non-positive reach projection makes the target turn pattern match training closely and consistently across episodes (worst-episode L1 1.37). But they still shift the reach by 0.20, because their reach contribution is negative and not zero. I'll tighten the selection to units whose reach projection is about zero (|c_reach| below a tolerance) while their turn and pull projections are positive. Then I'll check that the training reach barely changes while the target push still rises.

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