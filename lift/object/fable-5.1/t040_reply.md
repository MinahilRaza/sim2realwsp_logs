HYPOTHESIS: the target cube is ~17-20% larger and heavier; the policy's posture-defined hold set point is lowered by the wider/asymmetric finger readings, the bigger cube hangs lower in the fingers, and the heavier payload adds steady-state sag of the joint impedance controller, so the cube hovers ~1.3 cm lower and sags below 0.84 m; a secondary mode is a finger landing on / pinching the top of the wider cube because the policy closes at a height learned for the smaller cube with a lateral offset along the finger axis.

The attribution confirms the finger common-mode effect (+0.00015 linearised, matching the actual edit) but shows it is spread over ~90 first-layer units (the top 10 carry only 23%), i.e. a diffuse untrained input direction — which is why a layer-wide projection onto the antisymmetric part is the appropriate fix rather than a per-unit change. One more safety check concerns the failure-recovery behaviour: after a missed grasp the gripper is closed on nothing and the policy must reopen and re-approach; since the opening remap makes a fully closed empty gripper look "even more closed", I will compare the original and edited gripper/vertical commands on all recorded empty-closed states (opening <3 cm with the cube still on the table and >3 cm away) from the target failure (ep 2) and the training failures. The edited policy should command "open" (a7<0) at least as often as the original on these states; if it instead keeps closing/lifting, recovery would be impaired and I would reduce the remap slope.

```python
def empty_closed_states(o):
    O = o.reshape(-1,60); qs = O[:,56]-O[:,57]; d = np.linalg.norm(O[:,7:10],axis=1)
    m = (qs < 0.03) & (O[:,2] < 0.83) & (d > 0.03); return O[m], m
E_tg, m_tg = empty_closed_states(otg); E_tr, m_tr = empty_closed_states(otr)
for name,E in [('target',E_tg),('train',E_tr)]:
    A1 = act(E); A2 = act_w(cand,E)
    print('%s empty-closed states n=%d: a7<0 frac orig %.2f cand %.2f | a7 mean %+.3f -> %+.3f | vz %.5f -> %.5f | mean|da| %.3f' % (name, len(E), (A1[:,7]<0).mean(), (A2[:,7]<0).mean(), A1[:,7].mean(), A2[:,7].mean(), vz(A1).mean(), vz(A2).mean(), np.abs(A2-A1).mean()))
# also 'partially closed, cube on table' states (3cm<opening<7cm, d>3cm): the policy's reopening transition
def partial_states(o):
    O = o.reshape(-1,60); qs = O[:,56]-O[:,57]; d = np.linalg.norm(O[:,7:10],axis=1)
    m = (qs >= 0.03) & (qs < 0.075) & (O[:,2] < 0.83) & (d > 0.03); return O[m]
for name,o in [('target',otg),('train',otr)]:
    P = partial_states(o); A1 = act(P); A2 = act_w(cand,P)
    print('%s partial-open far states n=%d: a7<0 frac orig %.2f cand %.2f | a7 mean %+.3f -> %+.3f | vz %.5f -> %.5f' % (name, len(P), (A1[:,7]<0).mean(), (A2[:,7]<0).mean(), A1[:,7].mean(), A2[:,7].mean(), vz(A1).mean(), vz(A2).mean()))
# which episodes contribute (target)
ep_of = np.repeat(np.arange(20),500)[m_tg]; print('target empty-closed states by episode:', dict(zip(*np.unique(ep_of, return_counts=True))))
```