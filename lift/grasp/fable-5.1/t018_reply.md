HYPOTHESIS: the policy's gripper "close" decision in closed-finger states is a learned hysteresis (keep closing until the cube is ≥6–10 cm away), which in the target's stiff world produces permanent deadlocks (ep15: d = 5 cm, arm static) and its lift decision stalls when the finger readings are asymmetric (ep6/16/18).

The local Jacobians are dominated by noisy velocity/acceleration channels and do not isolate the finger-state pathway, so I will use counterfactual forward passes instead: in the target deadlock states I will (1) replace the finger readings with open values, (2) replace them with symmetric closed values (mean closure), (3) scale the gripper-to-cube vector to move the cube virtually farther away, and read off a_grip and the arm action; for ep6 I will check whether symmetrising the finger readings turns the arm action into the lift pattern seen in training holds (joint-2 and joint-4 actions strongly negative, as in training ep0/ep6 hold: mean −0.5/−0.3). This will tell me which input pathway to re-map.

```python
def act(obs): return policy_act(current_weights(), np.atleast_2d(obs))
def cf_report(i, t):
    o = otg[i,t].copy()
    base = act(o)[0]
    o_open = o.copy(); o_open[56]=0.0399; o_open[57]=-0.04; o_open[58:60]=0
    o_sym = o.copy(); m=(o[56]-o[57])/2; o_sym[56]=m; o_sym[57]=-m
    rows=[('orig',base),('fingers open',act(o_open)[0]),('fingers symm',act(o_sym)[0])]
    for s in [1.5,2.0,3.0]:
        oo=o.copy(); oo[7:10]*=s; rows.append((f'd x{s}',act(oo)[0]))
    print(f'target ep{i} t={t} d={np.linalg.norm(o[7:10]):.3f} g={o[56:58].round(4)} cube z={o[2]:.3f}')
    for k,a in rows: print(f'   {k:14s} arm={a[:7].round(2)} grip={a[7]:.2f}')
for i,t in [(6,250),(16,250),(18,250),(15,300)]: cf_report(i,t)
# training hold reference actions (lift phase just after grasp): mean action in steps t_lift-5..t_lift+15
ref=[]
for i in range(100):
    s=tr['is_success'][i]; 
    if s.sum()>50:
        t0=np.where(s)[0][0]; ref.append(A_tr[i,t0-5:t0+15].mean(0))
print('train mean action during lift onset', np.mean(ref,0).round(2))
```