HYPOTHESIS: The 1.2x larger target pot puts its handles 2.8 cm higher relative to the table and the pot bottom, but the policy regulates its arm height toward absolute levels learned for the training pot. In the approach, this drives the fingers into the higher bar or rim; in the hold, it keeps the pot about 2.8 cm too low.

Run 63 overturned part of my earlier conclusion. In the model, training arms started 2.8 cm higher or lower descend to the same absolute height (robot0 about 0.92 m, robot1 about 0.90 m). So the approach endpoint is position-regulated, not purely feedforward.

Yet the full perception shift in run 53 moved the target endpoint only 0.3-0.9 cm. The difference between the two tests is that run 53 also lowered the perceived handle and pot heights, whereas the real start shift left them unchanged. That suggests the approach endpoint depends on both the arm configuration and the absolute handle or pot height, and the two shifts cancelled.

Next I'll separate these in the target model:
- perceive only the joints (q, cos, sin) lower;
- joints plus eef;
- the full shift;
- only the handles and pot lower.

If the joints-only shift raises the target endpoint by about 2.8 cm while the handle/pot-only shift lowers it, the fix is a joint-configuration perception shift with handle and pot readings left unchanged.

```python
def perceive_parts(obs, dz, parts):
    return shift_parts(obs, -dz, parts)
variants = {'orig':None, 'q':('q',), 'q+eef':('q','eef'), 'full':('q','eef','pot','hdl'), 'pot+hdl':('pot','hdl')}
for nm,parts in variants.items():
    tf = (lambda o: o) if parts is None else (lambda o, p=parts: perceive_parts(o, 0.028, p))
    _,P = eval_model(Wc, tg, range(20), T=61, tf=tf)
    m = approach_metrics(P)
    zmin = [np.mean([p[:,2].min() for p in P[r]]) for r in (0,1)]
    z20 = [np.mean([p[20,2] for p in P[r]]) for r in (0,1)]
    print(f'TARGET perceive {nm:8s}: ' + ' | '.join(f'r{r}: zover {m[r][0]:+.3f} clean {m[r][2]:.2f} hover {m[r][3]:.2f} z20 {z20[r]:+.3f} z40 {m[r][4]:+.3f} zmin {zmin[r]:+.3f}' for r in (0,1)))
```