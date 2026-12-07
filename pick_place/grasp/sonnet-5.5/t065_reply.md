HYPOTHESIS: The target gripper's command slews about 3x more slowly. Grasps fail because the arm moves (carry onset) during the longer closing, since the learned finger-velocity brake sees only a third of its training signal. Releases are delayed by an extra ~10–15 steps of command unwinding, during which the arm carries the carton toward the compartment's −x edge.

Slowing the whole arm to restore the arm/gripper speed ratio is not feasible. 55–65% of arm outputs are saturated at ±1 (median |pre| 1.1–1.7), so scaling W2 rows would barely slow the saturated motions, even though joint motion is linear in unsaturated actions (gain ≈ 0.046–0.048 across magnitudes). I will keep E1 (finger-velocity input recalibration ×3) as the grasp-side fix and look for a release-side anticipation pathway. That needs a hidden representation that is active only late in the carry, as the carton nears the compartment. Routing it into the gripper output would let the policy start opening about 10 steps earlier, offsetting the longer unwinding, without touching the close command at grasp. I will profile every layer-1 unit across five windows in the training data: approach, closing, early carry, late carry (15–5 steps before the open command) and after release. Then I rank units by how selectively they are active in the late carry. A unit (or small set) with a clean late-carry signature and moderate arm influence would support a targeted readout edit. No selective unit would rule this out.

```python
prof={k:[] for k in ['appr','close','early','late','post']}
for e in range(100):
    t0=closeT.get(e); to=first_open_after_carry(tr,e); gs=tr['phase_first_step'][e,1]
    if t0 is None or to is None or gs<0 or to-25<=gs+10 or t0<25 or to>480: continue
    h1=policy_forward(W,tr['obs'][e])[4]
    prof['appr'].append(h1[t0-20:t0].mean(0)); prof['close'].append(h1[t0:t0+8].mean(0))
    prof['early'].append(h1[gs+10:to-25].mean(0)); prof['late'].append(h1[to-15:to-5].mean(0)); prof['post'].append(h1[to+10:to+40].mean(0))
P={k:np.array(v) for k,v in prof.items()}; print('n episodes',len(P['late']))
mL=P['late'].mean(0); others=np.stack([P[k].mean(0) for k in ['appr','close','early','post']])
# selectivity: late minus max/min of others (both signs), normalised by across-episode std in late window
sel_pos=mL-others.max(0); sel_neg=others.min(0)-mL
sdL=P['late'].std(0)+1e-6
sel=np.maximum(sel_pos,sel_neg)
idx=np.argsort(-sel)[:12]
print('unit | late | appr close early post | sel | sdLate | W2[7] | armeff')
for u in idx: print(f"{u:3d} {mL[u]:+.2f} | {others[0,u]:+.2f} {others[1,u]:+.2f} {others[2,u]:+.2f} {others[3,u]:+.2f} | {sel[u]:.2f} | {sdL[u]:.2f} | {W2m[7,u]:+.3f} | {armeff[u]:.3f}")
```