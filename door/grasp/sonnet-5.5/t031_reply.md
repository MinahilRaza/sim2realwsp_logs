HYPOTHESIS: a strong, early-saturated closing command during the pull would reduce the finger yield, because the squeeze force is proportional to how far the finger is from its commanded position. Within both environments, episodes whose command was already high in the window (c_mean15 > 0.75) show little finger yield (target: 0.002, 0.000, 0.003 against 0.015–0.025 for the others; training q1max 0.0245 against 0.030). Lower-c episodes yield to the limit.

This dose-response is observational and confounded, so it only supports, not proves, the mechanism. The target also makes the policy's a7 ≈ 0 (neutral) for the first 20 steps after turn completion in both environments, so the command drifts and the squeeze is weak at the moment of loading. Next I'll see how the policy's existing turned-phase closing circuit (units like 234, 194, 81, 10, ...) switches on as a function of the lever angle, so that I can amplify it in a controlled way rather than adding a new gate.

```python
bins_h=[(0,0.3),(0.3,0.8),(0.8,1.1),(1.1,1.3),(1.3,1.45),(1.45,1.54),(1.54,1.6)]
S10=order[:10]
print("a7 pre-clip by handle-angle bin (train all steps):")
rows=[]
for lo,hi in bins_h:
    m=(hh>=lo)&(hh<hi)
    rows.append((f"{lo}-{hi}",m.sum(),outa[m,7].mean(),(A_tr.reshape(-1,8)[m,7]>0).mean(),c7[m][:,S10].sum(1).mean(), *np.round(h1a[m][:,S10[:4]].mean(0),2)))
print(pd.DataFrame(rows,columns=['bin','n','a7_pre','frac a7>0','contrib S10','h1_234','h1_81','h1_10','h1_194']).round(3).to_string())
# h0-level selectivity: which h0 units read handle_qpos strongly
xn=(Oall-mean)/sd
print("handle_qpos normalised: mean/sd",mean[13].round(3),sd[13].round(3)," -> value at 1.2:",((1.2-mean[13])/sd[13]).round(2),"at 1.57:",((1.57-mean[13])/sd[13]).round(2))
wh=W0[:,13]; print("top |W0[:,13]| h0 units:",np.argsort(-np.abs(wh))[:8].tolist(), np.sort(-np.abs(wh))[:8].round(2).tolist())
# unit 234's dependence: pre-activation vs handle bins and its dominant inputs
for u in [234,194,81]:
    contrib_in=np.abs(W1[u])  # inputs from h0
    top_h0=np.argsort(-contrib_in)[:5]; print("unit",u,"top h0 inputs",top_h0.tolist(),W1[u,top_h0].round(2).tolist(), " b1",b1[u].round(2))
```