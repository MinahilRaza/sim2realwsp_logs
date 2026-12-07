HYPOTHESIS: the target gripper's position target ramps ~3x more slowly, delaying finger closure and (via wind-up of the ramped target while the fingers are blocked by the carton) delaying release by ~20 steps instead of ~7, while the policy's arm timing is configuration-driven, so grasps are missed/toppled and releases drift past the compartment.

The joint_acc input is essentially Δvel/dt and encodes the previous action's sign (joints 0,2,4,6 are dithered ±1 each step with |acc|≈1.6), so the policy's fine motion is a duty-cycle dither; under an arm slowdown by s both velocities and accelerations scale by ≈s, which supports compensating the velocity/acceleration/finger-velocity input columns by 1/s to keep the policy's perception consistent. To choose s I now compute the effective net-motion slowdown per phase accounting for dithering (window sums of signed actions), and the landing margins of placed cartons in training, which set the tolerance for extra drift during the slower release.

```python
def eff_ratio(s, seg_out, win=6):
    # net displacement ratio over windows: sum of clipped actions
    r=[]
    for v in seg_out:
        a = np.clip(v,-1,1); b = np.clip(s*v,-1,1)
        n = (len(v)//win)*win
        if n==0: continue
        sa = a[:n].reshape(-1,win,7).sum(axis=1); sb = b[:n].reshape(-1,win,7).sum(axis=1)
        r.append((np.abs(sb).sum(axis=0), np.abs(sa).sum(axis=0)))
    num = np.sum([x[0] for x in r],axis=0); den = np.sum([x[1] for x in r],axis=0)
    return num/den
for k,v in seg.items():
    print(k)
    for s in [0.33, 0.25, 0.2]:
        print(f'   s={s}: net-motion ratio per joint', eff_ratio(s, v).round(2), ' mean(j0-5)', eff_ratio(s,v)[:6].mean().round(2))
# landing positions of placed cartons at the last step in training successes
last = tr['obs'][:, -1, 7:10]
succ = tr['success'].astype(bool)
mx = last[succ,0]; my = last[succ,1]
print('\nlanding x: min %.3f max %.3f (bounds -0.095..0.10)  margin to bounds: low %.3f high %.3f' % (mx.min(), mx.max(), (mx+0.095).min(), (0.10-mx).min()))
print('landing y: min %.3f max %.3f (bounds 0.035..0.28)  margin to bounds: low %.3f high %.3f' % (my.min(), my.max(), (my-0.035).min(), (0.28-my).min()))
print('landing x pct', np.percentile(mx,[10,50,90]).round(3), ' y pct', np.percentile(my,[10,50,90]).round(3))
# in which direction does the hand drift during release?
dr=[]
for e,op,n,drift,gq in rows2:
    e=int(e); op=int(op); pl=int(op+n)
    dr.append(tr['obs'][e,pl,49:51]-tr['obs'][e,op,49:51])
dr=np.array(dr); print('release drift vector (dx,dy) median', np.median(dr,axis=0).round(3), ' 10/90 pct x', np.percentile(dr[:,0],[10,90]).round(3), ' y', np.percentile(dr[:,1],[10,90]).round(3))
```