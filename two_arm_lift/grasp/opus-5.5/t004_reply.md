HYPOTHESIS: unknown. The target successes look nearly identical to their training twins, so the change is subtle. It only shows up in some situations: holding the pot for a long time, or particular grasp geometries.

Target failures come in several forms. The pot is dropped after being held up for a long time (seed 56 around step 300, seeds 68 and 72 around steps 300-500, seed 11 after 400). It tilts and sinks (seed 73). It never gets lifted (seeds 53, 65). It falls off the table (seed 79). Since matched episodes start from the same initial state, step 0 should be identical in both environments. Any difference in the observation at step 0 would point to a sensing offset; any difference in how the same action plays out would point to a dynamics change. I will compare obs[0] field by field and the first actions. Then I will check how far the matched trajectories stay identical, and which fields diverge first.

```python
names = list(F.keys())
def field_diff(o1,o2):
    return {n: float(np.abs(o1[F[n]]-o2[F[n]]).max()) for n in names}
for e,s in enumerate(seeds_tg[:5]):
    d = field_diff(tg['obs'][e,0], tr['obs'][s,0])
    print(s, {k:round(v,5) for k,v in d.items() if v>1e-6})
    print('  act0 diff', np.abs(tg['actions'][e,0]-tr['actions'][s,0]).max())
# divergence over the first steps
for e,s in enumerate(seeds_tg[:6]):
    dd = np.abs(tg['obs'][e,:40]-tr['obs'][s,:40])
    first = [ (t, [names[i] for i,n in enumerate(names) if dd[t,F[n]].max()>1e-4]) for t in range(6)]
    print(s, first)
```