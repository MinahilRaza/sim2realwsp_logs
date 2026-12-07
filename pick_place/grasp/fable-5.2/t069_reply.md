HYPOTHESIS: The target gripper actuates about 3.1x slower (integrator step 0.059 instead of 0.183, plus about 2 steps of actuator lag); the policy starts and paces its finger closing for the fast gripper, so at the arm reversal the fingers are still well above carton width and the lifting hand tips the carton, and the release takes about 20 steps instead of 7, so the hand carries the carton 3-7 cm further toward the far edge of the compartment before it drops.

The real weight edit (gripper weights on seven phase units plus bias) reproduces the idealised offset exactly. With +0.8 the slow-gripper replay gives a median gap of 0.5 mm at the reversal, 73% of states within 5 mm and 90% within 10 mm (original: 13% and 32%), and the arm actions before the reversal barely change (sign changes of a1/a3 stay at 4%). The cost is earlier closing than in training: 60 mm is reached a median 9 steps before the reversal (training 6) and more than 12 steps before in 37% of states, and with the fast gripper model the same edit closes very early. An offset that is present through the whole approach is therefore blunter than it should be; ideally it would switch on only in the last 15-20 steps of the descent. So I now look for units that change sign during the approach itself and check when they do so relative to the reversal, for near, mid and far cartons. Units that switch a consistent 15-20 steps before the reversal in all three groups would let the offset start when the fingers begin to straddle the carton.

```python
ep_app = [(int(r.ep), int(r.t_rev), r.mx) for _, r in ls_tr.iterrows() if r.t_rev >= 55]
h_far = np.array([D['tr']['H1'][e, trv-45:trv-38].mean(0) for e, trv, _ in ep_app])
h_near = np.array([D['tr']['H1'][e, trv-7:trv-4].mean(0) for e, trv, _ in ep_app])
cons_a = ((np.sign(h_far) != np.sign(h_near)) & (np.abs(h_far) > 0.4) & (np.abs(h_near) > 0.3)).mean(0)
units_a = np.where(cons_a > 0.8)[0]
gA = pd.cut(pd.Series([m for _, _, m in ep_app]), [-1, 0.06, 0.146, 1], labels=['near', 'mid', 'far']).values
out = []
for u in units_a:
    ft = []
    for (e, trv, _) in ep_app:
        h = D['tr']['H1'][e, :, u]; s_end = np.sign(h[trv-7:trv-4].mean())
        t = trv - 5
        while t > trv - 50 and np.sign(h[t]) == s_end: t -= 1
        ft.append(trv - (t + 1))                      # steps before reversal at which the unit took its final (pre-grasp) sign
    ft = np.array(ft)
    out.append(dict(unit=int(u), cons=cons_a[u], h_k42=h_far[:, u].mean(), h_k5=h_near[:, u].mean(), w7=w7[u], k_med=np.median(ft), k_p10=np.quantile(ft, .1), k_p90=np.quantile(ft, .9), sd=ft.std(),
                    near=np.median(ft[gA == 'near']), mid=np.median(ft[gA == 'mid']), far=np.median(ft[gA == 'far']),
                    hold=S_tr['hold'][:, u].mean(), carry=S_tr['carry'][:, u].mean(), post=S_tr['post'][:, u].mean(), init=S_tr['init'][:, u].mean()))
FA = pd.DataFrame(out).sort_values('k_med', ascending=False)
print('units that change sign during the approach (k = steps before reversal at which they take their final sign):')
print(FA.round(2).to_string(index=False))
```