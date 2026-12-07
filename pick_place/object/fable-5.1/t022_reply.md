HYPOTHESIS: The target carton is ~3.7 cm shorter; the policy's plunge is already the fastest pure-vertical descent its saturated joints allow (~5 mm/step), so the only way to grasp lower is timing — the close command fires at plunge onset and the fingers (fixed speed) touch after ~1.3 cm of descent, which is 2-4 cm below the tall carton's top but at the shorter carton's edge; delaying the close by ~4 steps relative to the plunge would restore the depth.

The Jacobian shows why a faster plunge is impossible: with j2 at +1 and dx ≈ 0 required, the max vertical speed is ≈ 4.4-5.8 mm/step, which is what the policy already does, and pushing j4 negative would drag the hand 4 mm/step toward the base and off the carton. So the lever is the close timing. A global grip bias is dangerous (lift/carry grip pre-clip 10th percentile is only +0.6, so −1.5 would open the gripper during carry), so I will look for a selective pathway: which h1 units carry the grip output during the plunge (tc…tc+6) versus during grasp/lift/carry hold, and whether their W2 weights can be reduced to delay only the plunge-time close. I will also verify what the plunge joint commands look like when the fingers are perceived as still open (does j2/j6 drive continue?), since the delayed close relies on the plunge continuing a few more steps.

```python
# h1 activations and grip contributions by state
def collect(D, eps, sel):
    H = []; 
    for e in eps:
        o = D['obs'][e]; _,_,_,_,h1e,_ = policy_forward(W, o)
        idx = sel(e)
        if len(idx): H.append(h1e[idx])
    return np.concatenate(H)
tc_of = {int(r[0]): int(r[1]) for r in rec_tr}
H_plunge = collect(TR, tc_of.keys(), lambda e: np.arange(tc_of[e], tc_of[e]+7))
H_approach = collect(TR, tc_of.keys(), lambda e: np.arange(max(30,tc_of[e]-40), tc_of[e]-10))
H_hold = collect(TR, range(100), lambda e: np.where(TR['phases'][e][:,1] & (np.arange(500) > TR['phase_first_step'][e][1]+8) & (~TR['phases'][e][:,4]))[0])
H_place = collect(TR, range(100), lambda e: np.where(TR['phases'][e][:,4] & ~TR['phases'][e][:,1])[0][:40])
print('samples: plunge', len(H_plunge), 'approach', len(H_approach), 'hold', len(H_hold), 'place(released)', len(H_place))
W2 = W['W2']; b2 = W['b2']
c_pl = W2[7]*H_plunge.mean(0); c_ap = W2[7]*H_approach.mean(0); c_ho = W2[7]*H_hold.mean(0); c_pc = W2[7]*H_place.mean(0)
print('grip pre-clip means: plunge %.2f approach %.2f hold %.2f place %.2f (b2=%.2f)' % (c_pl.sum()+b2[7], c_ap.sum()+b2[7], c_ho.sum()+b2[7], c_pc.sum()+b2[7], b2[7]))
# units whose contribution rises most from approach to plunge (drive the close) 
delta = c_pl - c_ap
top = np.argsort(-delta)[:15]
print('top units driving plunge-close (unit, dC approach->plunge, C_plunge, C_hold, C_place, W2 grip weight):')
for u in top: print(f'  {u:3d}  {delta[u]:+.3f}  {c_pl[u]:+.3f}  {c_ho[u]:+.3f}  {c_pc[u]:+.3f}  w={W2[7,u]:+.3f}  h1 mean plunge {H_plunge[:,u].mean():+.2f} approach {H_approach[:,u].mean():+.2f} hold {H_hold[:,u].mean():+.2f}')
print('sum of top-15 deltas: %.2f of total delta %.2f' % (delta[top].sum(), delta.sum()))
```