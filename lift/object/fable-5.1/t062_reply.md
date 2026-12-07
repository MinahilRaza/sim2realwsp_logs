HYPOTHESIS: The target cube is larger and heavier; besides the hover sag (fixed by A+B+D), the policy's lateral approach has a ~36 % proportional tracking error plus a ≈+0.4 cm constant bias along the finger axis, because its lateral command weights the arm's own absolute displacement more than the cube's; removing the absolute-y pull and the bias (edit L04, now saved) centres the descent and should avoid fingertip-on-cube collisions.

With the saved weights the quasi-static hover model (validated: the original policy's hover command equals the sag need in both environments) predicts every held target episode ends at ≥ 0.856 m (eps 10/15: 0.856/0.863, +1.7–2.5 cm) and train hovers at 0.86–0.91 m, so the sag mode has ≥1.6 cm margin. The remaining shared failure class is late slip-out of near-45° (diagonal) grasps (train 8, 22, 37, 38). Before deciding whether the analogous x-direction correction (the arm also only tracks 48 % of the cube's x displacement, leaving up to 2 cm perpendicular offset) is worth adding, I check in the training data whether the perpendicular offset or other geometric factors distinguish successful from failed diagonal grasps; if |off_p| predicts slip-outs, the x fix addresses a real cause, otherwise I leave x alone to limit risk.

```python
tr2 = tr.copy(); tr2['absrel']=tr2.rel.abs(); tr2['abs_off_p']=tr2.off_p.abs(); tr2['abs_off_f']=tr2.off_f.abs()
diag = tr2[tr2.absrel>30]
print('diagonal grasps (|rel|>30): n=%d success rate %.2f ; non-diagonal n=%d success %.2f' % (len(diag), diag.succ.mean(), (tr2.absrel<=30).sum(), tr2[tr2.absrel<=30].succ.mean()))
for c in ['abs_off_p','off_p','abs_off_f','off_f','cx','cy','hs','g2cz_on','absrel']:
    s=diag[diag.succ][c]; f=diag[~diag.succ][c]
    print('  %-9s succ mean %+.4f (sd %.4f)  fail mean %+.4f (sd %.4f)' % (c, s.mean(), s.std(), f.mean(), f.std()))
# hover-phase perpendicular offset (g2c x) and its relation to slip for all episodes that lifted
rows=[]
for i in range(100):
    cz=otr[i,:,2]; lifted=np.where(cz>0.835)[0]
    if len(lifted)==0: continue
    s=lifted[0]; e=min(500,s+60); seg=otr[i,s:e]
    rows.append(dict(ep=i, succ=bool(dtr.succ[i]), rel=abs(tr2.set_index('ep').rel[i]), g2cx_h=seg[:,7].mean(), g2cy_h=seg[:,8].mean(), g2cz_h=seg[:,9].mean(), qs_h=(seg[:,56]-seg[:,57]).mean(), dropped=bool((cz[e:]<0.835).any()) if e<500 else False))
H=pd.DataFrame(rows)
print('lifted episodes n=%d; dropped later n=%d' % (len(H), H.dropped.sum()))
for c in ['g2cx_h','g2cy_h','g2cz_h','qs_h','rel']:
    print('  %-7s held: mean %+.4f sd %.4f | dropped: mean %+.4f sd %.4f' % (c, H[~H.dropped][c].mean(), H[~H.dropped][c].std(), H[H.dropped][c].mean(), H[H.dropped][c].std()))
print(H[H.dropped].round(4).to_string(index=False))
```