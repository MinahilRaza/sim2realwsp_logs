HYPOTHESIS: The target's only change is a corrupted cube-position observation: a constant bias of (+0.0100, 0, 0) m plus white noise (σ ≈ 3 mm). The bias makes the policy grasp too far toward the cube's −x edge. Fix A cancels it exactly at the input to the first layer.

The pathway dose-response in run 18 is clean, with grasp-phase commanded eef-x shift from the bias measured on corrupted training states:
- No correction leaves +2.91 mm/step.
- Correcting only the relative pathway (g2c_x) leaves +2.04, and only the absolute pathway (cube_x) leaves +0.84.
- Correcting both (Fix A) leaves −0.06. Over-correction (1.5×) flips the sign to −1.62.

So both pathways contribute, the absolute cube_x pathway carrying about 70% of the effect, and only the full, physically matched correction cancels it. Now I'll localise the effect to first-layer units. Each unit's pre-activation shift from the bias is analytic (0.01·(W0[:,0]/σ0 + W0[:,7]/σ7)). I'll rank units by that shift times their average slope (1 − h0²) in the grasp phase, then test a sparse alternative that corrects only the top-k units' b0 (k = 5, 10, 20, 40). If a handful of units carry most of the effect, I've found the responsible units. I'll then compare this sparse fix against the dense Fix A on residual action shift; Fix A should remain the better choice unless the sparse fix matches it.

```python
dpre = 0.01*(W_orig['W0'][:,0]/sd[0] + W_orig['W0'][:,7]/sd[7])   # pre0 shift due to bias (normalised units)
_,_,h0_g,_,_,_ = policy_forward(W_orig, O[gp])
slope = (1-h0_g**2).mean(0)
eff = np.abs(dpre)*slope
order = np.argsort(-eff)
print('top 15 units by |dpre|*slope:', order[:15]); print('  dpre', dpre[order[:15]].round(3)); print('  slope', slope[order[:15]].round(2))
print('share of total eff in top 5/10/20/40:', [round(eff[order[:k]].sum()/eff.sum(),3) for k in (5,10,20,40)])
rows=[]
for k in (5,10,20,40,256):
    b0s = W_orig['b0'].copy(); idx=order[:k]; b0s[idx] -= dpre[idx]
    r=eval_variant(b0s); r['variant']=f'sparse top{k}'; rows.append(r)
print(pd.DataFrame(rows).set_index('variant').round(3).to_string())
```