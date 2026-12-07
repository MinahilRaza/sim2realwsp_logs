HYPOTHESIS: the policy has a "lever fully turned" circuit that switches on sharply near handle_qpos ≈ 1.45 (units such as 194 and 10 go from about 0 to about ±0.92) and sets the closing command for the whole pull. Amplifying only those sharp units, rather than the ones that ramp in earlier at 0.8–1.1 rad, would raise a7 only once the lever is at its stop, which is when the load starts.

I'll select the units by how sharply their contribution to a7 jumps between the bins 1.3–1.45 and 1.45–1.54. Then I'll check how their summed contribution varies across all handle-angle bins, to choose a set that mostly changes the closing command after the turn is complete.

```python
def bin_mean(arr,lo,hi): 
    m=(hh>=lo)&(hh<hi); return arr[m].mean(0)
cb=[bin_mean(c7,lo,hi) for lo,hi in bins_h]   # list of [256]
cb=np.array(cb)   # [7,256]
jump=cb[5]-cb[4]          # 1.45-1.54 vs 1.3-1.45
late=cb[6]
earlyc=cb[0:5]
# criteria: big jump, small contribution in bins 0..4
score=jump-0.5*np.abs(earlyc).max(0)
ordj=np.argsort(-score)[:20]
print(pd.DataFrame({'unit':ordj,'W2_7':W2[7,ordj],'c_b0':cb[0,ordj],'c_b1':cb[1,ordj],'c_b2':cb[2,ordj],'c_b3':cb[3,ordj],'c_b4':cb[4,ordj],'c_b5':cb[5,ordj],'c_b6':cb[6,ordj]}).round(3).to_string())
for K in [4,8,12,16,20]:
    S=ordj[:K]; print(f"K={K}: per-bin summed contrib:",cb[:,S].sum(1).round(3))
```