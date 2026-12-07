HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo about half as stiff. The arm therefore moves at ~0.5–0.7× the training speed, and the policy, which reads its low joint_vel as "arriving", closes the gripper too early and above or off the carton, toppling it or pinching weakly.

The first-closure probe is fast (0.4 s per 100 episodes) and reproduces best_1's stored value on the target plant (42 good / 53 high). So I can run a full comparison table cheaply. I'll evaluate orig, vel1.2/1.4 alone, QP only, the vel+QP combinations and the C8 refinements (gripper_qvel gain, opening offset) on all five plants. The target-like plants are d2, d1 and d3 delay; the others are a mid stiffness and the train plant. The deciding question is whether any variant keeps best_1's target gain while losing fewer train-plant closures. If none does, best_1 stays.

```python
allc = OrderedDict()
allc['orig'] = {k: v.copy() for k, v in W.items()}
for k_, v_ in C6.items():
    if k_ != 'orig': allc[k_] = v_
for k_, v_ in C8.items():
    if k_ != 'best_1': allc[k_] = v_
allc['best_1'] = C8['best_1']
G = {}
for cn, Wc in allc.items():
    for pn, pv in plants_y.items():
        c_, m_, _ = closure_summary(Wc, *pv); G[(cn, pn)] = (c_['good'], c_['high'], c_['offset'], c_['none'], m_)
gd = pd.Series({k: v[0] for k, v in G.items()}).unstack()[list(plants_y)]
hi = pd.Series({k: v[1] for k, v in G.items()}).unstack()[list(plants_y)]
no = pd.Series({k: v[3] for k, v in G.items()}).unstack()[list(plants_y)]
print('GOOD\n', gd.loc[list(allc)]); print('HIGH\n', hi.loc[list(allc)]); print('NONE\n', no.loc[list(allc)])
```