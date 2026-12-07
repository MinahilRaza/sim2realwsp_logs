HYPOTHESIS: The target arm has a weaker joint servo (kp about 25 instead of 50) plus about 2 steps of action latency. While the force-limited handle turns slowly, the free hand orientation and elbow posture run ahead of it, and the policy, reading turning progress from that posture (mainly hand orientation along Dq), switches to its pull phase before the latch.

The lead-tolerance test strongly favours the reading edit. a1 against added posture lead on recorded target pre-onset states (handle 0.9–1.13):

| Added lead (rad) | 0 | 0.2 | 0.4 | 0.6 | 0.8 |
|---|---|---|---|---|---|
| Original | 0.92 | 0.82 | 0.66 | 0.47 | 0.28 |
| R1.0 (orientation only) | 0.99 | 0.98 | 0.94 | 0.88 | 0.78 |
| Orientation full + joint half | ≥0.94 at every level up to 1.2 | | | | |

Failures need roughly 0.1–0.25 rad of extra margin to reach the latch, so R1.0 should cover the recorded cases. The joint-half variant adds margin for harder unseen placements at the cost of larger side effects.

Before choosing, three checks remain:

1. **Training phase switch.** The phase switch in training must still happen. The edited policies should keep a1 near 1 before the latch and still drop it in the pull phase (hinge > 0.1). I check this with a1 binned by phase.
2. **Gain family on the same metric.** For the required comparison of fundamentally different fixes, I compute the lead-tolerance curve for the gain/damping family (velocity halving, and gain 2 on joints 0–3 and 5 with velocity halving).
3. **Stability.** The reading edits should leave the latency loop's fast mode essentially unchanged.

```python
def a1_phase(Wd, O, eps):
    out=[]
    for lo,hi,lab,hcond in [(0.9,1.13,'hq.9-1.13',lambda g: g<0.05),(1.13,1.4,'hq1.13-1.4',lambda g: g<2),(1.4,2,'hq>1.4,hg<.1',lambda g: g<0.1),(1.4,2,'hg .1-.2',lambda g:(g>=0.1)&(g<0.2)),(1.4,2,'hg>.2',lambda g: g>=0.2)]:
        S = np.concatenate([O[e][(O[e,:,13]>=lo)&(O[e,:,13]<hi)&hcond(O[e,:,6])] for e in eps])
        out.append(policy_act(Wd,S)[:,1].mean() if len(S) else np.nan)
    return np.round(out,2)
print('a1 by phase [hq.9-1.13, hq1.13-1.4, hq>1.4&hg<.1, hg .1-.2, hg>.2]')
for name, Wd in [('orig',Wo),('R1.0',RS['R1.0']),('RQ1+RJ.5',RS['RQ1+RJ.5'])]:
    print(f'{name:10s} train {a1_phase(Wd,O_tr,trS)}  tg succ {a1_phase(Wd,O_tg,succ)}')
print('lead tolerance (target pre-onset, a1 vs added lead 0..1.2) for gain family:')
for name in ['vel.5','k=2(j0-3,5)+vel.5','k=sqrt2+vel.5']:
    Wd = CANDS[name]; print(f'{name:20s}', np.round([policy_act(Wd, S_l_tg + L*dl1[None])[:,1].mean() for L in leads],2))
for name, Wd in [('R1.0',RS['R1.0']),('RQ1+RJ.5',RS['RQ1+RJ.5'])]:
    a = eval_model(Wd,'turn','tg'); b = eval_model(Wd,'reach','tg'); c = eval_model(Wd,'turn','tr')
    print(f'{name:10s} stability: tg turn {a[0]:.3f}/{a[1]:.3f}  tg reach {b[0]:.3f}/{b[1]:.3f}  tr turn {c[0]:.3f}/{c[1]:.3f}')
```