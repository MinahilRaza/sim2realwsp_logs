HYPOTHESIS: The target gripper actuates about 3.1x slower (integrator step 0.059 instead of 0.183, plus about 2 steps of actuator lag); the policy starts and paces its finger closing for the fast gripper, so at the arm reversal the fingers are still well above carton width and the lifting hand tips the carton, and the release takes about 20 steps instead of 7, so the hand carries the carton 3-7 cm further toward the far edge of the compartment before it drops.

The run failed because no unit met my strict criterion of a consistent sign change during the approach in more than 80% of episodes, so the result table was empty. That is itself informative: approach progress is encoded in graded, variable activations rather than clean switches. I will repeat the analysis with a graded criterion: units whose mean activation changes by more than 0.9 between 42 and 5 steps before the reversal, and for each the step at which it crosses its own midpoint level, by carton position. If some units cross their midpoint at a consistent 15-20 steps before the reversal in all groups, they can carry a late-approach offset; if their timing differs as much between near and far cartons as the closing drive does, then a phase-wide offset remains the more honest choice.

```python
dmean = h_near.mean(0) - h_far.mean(0)
units_a = np.where(np.abs(dmean) > 0.9)[0]
out = []
for u in units_a:
    mid = 0.5*(h_near[:, u].mean() + h_far[:, u].mean()); s_end = np.sign(dmean[u])
    ft = []
    for (e, trv, _) in ep_app:
        h = D['tr']['H1'][e, :, u]
        t = trv - 5
        while t > trv - 50 and np.sign(h[t] - mid) == s_end: t -= 1
        ft.append(trv - (t + 1))
    ft = np.array(ft)
    out.append(dict(unit=int(u), h_k42=h_far[:, u].mean(), h_k5=h_near[:, u].mean(), w7=w7[u], k_med=np.median(ft), k_p10=np.quantile(ft, .1), k_p90=np.quantile(ft, .9), sd=ft.std(),
                    near=np.median(ft[gA == 'near']), mid=np.median(ft[gA == 'mid']), far=np.median(ft[gA == 'far']), never=(ft <= 5).mean(),
                    hold=S_tr['hold'][:, u].mean(), carry=S_tr['carry'][:, u].mean(), post=S_tr['post'][:, u].mean(), init=S_tr['init'][:, u].mean()))
FA = pd.DataFrame(out).sort_values('k_med', ascending=False)
print('%d units whose mean activation changes by >0.9 during the approach; k = steps before reversal at which they cross their midpoint for good' % len(FA))
print(FA.round(2).to_string(index=False))
```