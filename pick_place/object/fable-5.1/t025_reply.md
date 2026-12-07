HYPOTHESIS: The target carton is ~3.7 cm shorter; the policy closes the gripper on its velocity-state plunge trigger with almost no regard to the hand's height above the carton, so on the shorter carton the fingers close around its top edge; conditioning the close on the grip site being within ~4 cm of the carton centre (a height comparator on rel z) would make the grasp depth follow the carton.

With the fingers held open the recorded plunge states still produce a descent (median −2.4 mm/step, j2 +, j6 −), so a vetoed close lets the hand keep sinking to the threshold, and the policy still "wants" to close (grip pre-clip median +2.8) so the close fires as soon as the veto lifts; hold rel z drifts < 5 mm (99th pct), far from a 1.3 cm margin. To implement the comparator I need two units whose current roles are negligible: I now rank h0 and h1 units by how little their activity varies (near-constant units act as biases that can be moved into b1/b2), and measure directly the action change over all recorded observations when each candidate is replaced by its mean (the exact operation I will perform), to pick units whose removal changes actions by < ~0.01.

```python
h0_std = h0.std(0); h1_std = h1.std(0)
cand0 = np.argsort(h0_std)[:10]; cand1 = np.argsort(h1_std)[:10]
print('h0 units with smallest std:', cand0, h0_std[cand0].round(4), 'means', h0[:,cand0].mean(0).round(3))
print('h1 units with smallest std:', cand1, h1_std[cand1].round(4), 'means', h1[:,cand1].mean(0).round(3))
def actions_with_removed(u0=None, v1=None):
    Wm = {k: v.copy() for k,v in W.items()}
    if u0 is not None:
        m = h0[:,u0].mean(); Wm['b1'] = Wm['b1'] + Wm['W1'][:,u0]*m; Wm['W1'][:,u0] = 0
    if v1 is not None:
        m = h1[:,v1].mean(); Wm['b2'] = Wm['b2'] + Wm['W2'][:,v1]*m; Wm['W2'][:,v1] = 0
    return policy_act(Wm, Oall), Wm
a_base = policy_act(W, Oall)
print('replace h0 unit by its mean -> action change (max, mean|.|, frac>0.05) over all recorded obs:')
for u in cand0[:6]:
    a1,_ = actions_with_removed(u0=u); d = np.abs(a1-a_base); print(f'  h0 {u:3d}: max {d.max():.3f} mean {d.mean():.4f} frac>0.05 {(d>0.05).mean():.4f}  grip max {d[:,7].max():.3f}')
print('replace h1 unit by its mean:')
for v in list(cand1[:5]) + [137]:
    a1,_ = actions_with_removed(v1=v); d = np.abs(a1-a_base); print(f'  h1 {v:3d}: max {d.max():.3f} mean {d.mean():.4f} frac>0.05 {(d>0.05).mean():.4f}  grip max {d[:,7].max():.3f}')
```