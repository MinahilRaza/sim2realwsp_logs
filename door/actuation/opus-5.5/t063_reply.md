HYPOTHESIS: The target arm has a weaker joint servo (kp about 25 instead of 50) plus about 2 steps of action latency. At the lever, the contact-constrained hand position advances only as fast as the force-limited handle (0.5–0.64 times training), while the unconstrained hand orientation and elbow configuration advance at the free servo speed (about 0.75 times). The hand pitches ahead of the handle, and the policy, which uses hand orientation as a turning-progress cue, enters its pull phase (a1 down) before the latch at 1.13 rad.

The pivot fit shows the posture lead is not the hand slipping along the lever. In failing episode 4 at handle 1.0, the hand sits at the same point on the lever as in the matched training episode (radius 0.118 vs 0.117 m, angle about the pivot 0.95 vs 0.94 rad). The lead is therefore in degrees of freedom the contact does not constrain: hand orientation and elbow configuration.

Failing episodes press the lever further out (radius about 0.12–0.13 m vs 0.08–0.10 m), so the lever turns less per unit of arm motion. These door placements are inherently slower to turn, which explains why the same episodes fail. The earlier onset swaps showed that restoring eef_quat alone brings a1 back to about 0.84.

A reading-level fix would make the policy take this progress cue from the measured handle angle instead of from hand orientation along the lead direction. Before building it, this run characterizes the orientation-lead direction in the eef_quat/eef_quat_site inputs:

- **Direction.** Mean normalized difference between onset states and the matched training states.
- **Usage in training.** How strongly this coordinate varies in reach, turn and pull, and how well it is predicted by the handle angle during the turn.
- **Effect on a1.** Whether removing only that one-dimensional component at onset restores a1.

If the coordinate is tightly tied to handle angle in the turn, varies little in reach, and removing it restores a1, a narrow input re-mapping is justified.

```python
qi = list(range(52,60))
Dq_raw = np.concatenate([OnS[:, qi] - OnR[:, qi]]).mean(0)           # raw quat lead (onset - restored)
Dq_n = Dq_raw / sig[qi]                                               # in normalized units
Dq_u = Dq_n / np.linalg.norm(Dq_n)
print('raw quat lead', np.round(Dq_raw,3), ' |norm-space|', np.linalg.norm(Dq_n).round(2))
def proj(O): return ((O[..., qi] - NORM['obs_mean'][qi]) / sig[qi]) @ Dq_u
P = proj(O_tr)   # (100,500)
hqT = O_tr[:,:,13]; hgT = O_tr[:,:,6]
mR = (hqT<0.02); mT = (hqT>0.05)&(hqT<1.13)&(hgT<0.05); mP = (hgT>0.1)
for lab, m in [('reach',mR),('turn',mT),('pull',mP)]:
    print(f'train {lab:5s}: proj mean {P[m].mean():+.2f} sd {P[m].std():.2f}')
# late reach (last 10 steps before contact) consistency across episodes
late = []
for e in trS:
    t0 = first(O_tr[e,:,13]>0.02); late.append(P[e, max(t0-5,0)])
print('train proj just before contact: sd across eps', np.std(late).round(2), 'mean', np.mean(late).round(2))
# within-turn relation to hq
X = hqT[mT]; Y = P[mT]; c = np.polyfit(X, Y, 1); r2 = 1-((Y-np.polyval(c,X))**2).sum()/((Y-Y.mean())**2).sum()
print('train turn: proj = %.2f + %.2f*hq, R2 %.2f, resid sd %.2f' % (c[1], c[0], r2, np.std(Y-np.polyval(c,X))))
for lab,O,eps in [('tg succ',O_tg,succ),('tg fail',O_tg,fails)]:
    Pt = proj(O); res=[]
    for e in eps:
        m = (O[e,:,13]>0.5)&(O[e,:,13]<1.13)&(np.arange(500)<(ons.get(e,500)))
        res.append((Pt[e,m] - np.polyval(c, O[e,m,13])).mean())
    print(f'{lab}: turn residual (lead in proj units) mean {np.mean(res):+.2f}  per ep {np.round(res,2)}')
# counterfactual: remove only the 1-D lead component at onset
xo = normalize(OnS); xr = normalize(OnR)
lead_c = (xo[:, qi] - xr[:, qi]) @ Dq_u
On2 = OnS.copy(); On2[:, qi] = OnS[:, qi] - (lead_c[:,None]*Dq_u[None])*sig[qi]
print('a1 onset', policy_act(Wo,OnS)[:,1].mean().round(2), ' 1-D quat-lead removed', policy_act(Wo,On2)[:,1].mean().round(2), ' full quat swap', policy_act(Wo, np.where(np.isin(np.arange(64),qi)[None], OnR, OnS))[:,1].mean().round(2))
```