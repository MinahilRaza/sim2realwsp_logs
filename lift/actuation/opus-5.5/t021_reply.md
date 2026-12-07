HYPOTHESIS: The early (too high) close in the target comes from the policy reading a different arm state at the same height (a slower descent caused by the 2-step delay plus halved stiffness, which changes joint configuration, orientation, velocities and gripper state), not from velocity scaling alone; the policy closes about 1.1 cm too high, grips the top of the cube, and the cube is held low or slips.

The counterfactual refutes the simple velocity-pathway explanation. Scaling target joint velocities to training speed (×1.41) does not delay the close (median close height -2.34 vs -2.23 cm), and changing joint acceleration does not help either. On training states, slowing velocities to ×0.71 shifts the close only partially higher (-0.80 → -1.14 cm), so velocity explains at most about a third of the shift. Something else in the state at a given height differs. To localize it, I'll take matched pairs, a target state and a training state of the same episode at the same gripper-to-cube height during the descent, and swap one input group at a time from training into target (and the reverse). I'll measure how much each swap moves a7 toward the other environment's value. Whichever group closes most of the a7 gap is the input pathway that causes the early close.

```python
groups = list(F.keys())
def matched_pairs(e, hmin=-4.5, hmax=-0.5):
    otr=tr['obs'][e].astype(np.float64); otg=tg['obs'][e].astype(np.float64)
    # descent part: before first lift and before closing completes; use steps where open>0.07 (fingers still open) 
    def desc_idx(o):
        op=o[:,56]-o[:,57]; gz=o[:,9]*100
        idx=[t for t in range(5,300) if op[t]>0.075 and hmin<gz[t]<hmax and np.linalg.norm(o[t,7:9])<0.04]
        return np.array(idx)
    it=desc_idx(otr); ig=desc_idx(otg)
    if len(it)==0 or len(ig)==0: return None
    pairs=[(tg_t, it[np.argmin(np.abs(otr[it,9]-otg[tg_t,9]))]) for tg_t in ig]
    return otr, otg, pairs
eff_tg={g:[] for g in groups}; eff_tr={g:[] for g in groups}; gaps=[]
for e in range(20):
    mp=matched_pairs(e)
    if mp is None: continue
    otr,otg,pairs=mp
    A=np.array([otg[p[0]] for p in pairs]); B=np.array([otr[p[1]] for p in pairs])
    aA=policy_forward(Worig,A)[5][:,7]; aB=policy_forward(Worig,B)[5][:,7]
    gaps.append(aB-aA)
    for g in groups:
        A2=A.copy(); A2[:,F[g]]=B[:,F[g]]; eff_tg[g].append(policy_forward(Worig,A2)[5][:,7]-aA)
        B2=B.copy(); B2[:,F[g]]=A[:,F[g]]; eff_tr[g].append(policy_forward(Worig,B2)[5][:,7]-aB)
gap=np.concatenate(gaps)
print('n pairs', len(gap), 'mean a7(train state) - a7(target state) at same height:', gap.mean().round(3))
tab=pd.DataFrame({'tg<-tr swap: d a7':{g:np.concatenate(eff_tg[g]).mean() for g in groups},
                  'tr<-tg swap: d a7':{g:np.concatenate(eff_tr[g]).mean() for g in groups}})
print(tab.round(3).to_string())
```