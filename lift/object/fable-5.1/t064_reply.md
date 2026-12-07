HYPOTHESIS: The target cube is larger and heavier; besides the hover sag (fixed by A+B+D), the policy's lateral approach has a ~36 % proportional tracking error plus a ≈+0.4 cm constant bias along the finger axis, because its lateral command weights the arm's own absolute displacement more than the cube's; removing the absolute-y pull and the bias (edit L04, now saved) centres the descent and should avoid fingertip-on-cube collisions.

Extrapolation to cubes ±4 cm off looks the same as the base (monotone, similar magnitudes and saturation), and the arm-displacement restoring response of L04 remains monotone and strong at ±3 cm. One item to understand: joint 2's output saturates more often in lift/hover with the saved weights (hover 27 % → 35 %, lift 7 % → 16 %); if that reflects a step-to-step sign-alternating (jittering) command rather than a steady push it could shake the held cube. I will look at the hover joint-2 command time series (recorded original, base, saved) in target episodes: mean value, fraction of sign changes between consecutive steps, and the resulting mean lateral-y velocity proxy, to see whether the saturation is a steady lateral drift command (benign, bounded by the restoring force) or oscillation.

```python
def j2_stats(getA, o, idxs, dtab, label):
    vals=[]; flips=[]; vy_=[]; sat=[]
    for i in idxs:
        t=dtab.t[i]
        if pd.isna(t): continue
        s=min(499,int(t)+40); A2=getA(i,s); a2=A2[:,2]
        vals.append(a2.mean()); flips.append((np.sign(a2[1:])!=np.sign(a2[:-1])).mean()); vy_.append(vlat(A2)[:,1].mean()); sat.append((np.abs(a2)>0.98).mean())
    print('%-22s joint2 hover: mean a2 %+.3f | sat frac %.3f | sign-flip frac %.3f | mean vy proxy %+.5f' % (label, np.mean(vals), np.mean(sat), np.mean(flips), np.mean(vy_)))
for env,o,a,d,idxs in [('target',otg,atg,dtg,range(20)),('train',otr,atr,dtr,range(100))]:
    print(env)
    j2_stats(lambda i,s: a[i,s:500], o, idxs, d, '  recorded original')
    j2_stats(lambda i,s: act_w(Wbase,o[i,s:500]), o, idxs, d, '  base A+B+D')
    j2_stats(lambda i,s: act_w(Ws,o[i,s:500]), o, idxs, d, '  saved L04')
# per-episode joint-2 hover mean for target under saved weights, and the corresponding recorded g2c_y / eef y
rows=[]
for i in range(20):
    t=dtg.t[i]; s=int(t)+40; A2=act_w(Ws,otg[i,s:500]); Ab=act_w(Wbase,otg[i,s:500])
    rows.append(dict(ep=i, a2_saved=A2[:,2].mean(), a2_base=Ab[:,2].mean(), a2_rec=atg[i,s:500,2].mean(), eef_y=otg[i,s:500,46].mean(), cube_y=otg[i,s:500,1].mean(), vy_saved=vlat(A2)[:,1].mean(), vy_base=vlat(Ab)[:,1].mean()))
D2=pd.DataFrame(rows); print(D2.round(4).to_string(index=False))
print('corr(a2_saved, eef_y) %.2f ; corr(a2_base, eef_y) %.2f' % (np.corrcoef(D2.a2_saved,D2.eef_y)[0,1], np.corrcoef(D2.a2_base,D2.eef_y)[0,1]))
```