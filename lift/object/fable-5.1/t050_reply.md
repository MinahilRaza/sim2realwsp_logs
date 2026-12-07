HYPOTHESIS: The target cube is larger and heavier; besides the hover sag (fixed by A+B+D), the policy's lateral approach has a ~36 % proportional tracking error in the cube's world-y (finger-axis) position because its lateral command weights the arm's own absolute displacement (−0.042/cm) more than the cube's displacement (+0.027/cm), so the arm settles at 64 % of the way from an effective home (y ≈ −1.5 cm) to the cube and fingers land on top of the wider cube for far-+y cubes.

Removing the absolute lateral-y pull (eef_y + joint direction) makes the lateral loop relative as predicted (cube/arm response ratio 0.65 → 1.02, settle slope 0.39 → −0.06), but the per-state scatter of the predicted settle point did not shrink (sd 0.6 cm, max 2.9 cm), so something else now dominates the residual — possibly coupling with the cube x position (the x pull is untouched), a flatter zero crossing making the predictor noisier, or multiple crossings. I will inspect the per-episode predicted settle offsets under V1/V2 against cube x, cube y and the recorded offset, and look at the vy-vs-displacement curves for the worst states, to see whether the scatter is a real policy property (which would need a different fix) or a predictor artefact.

```python
def settle_table(Wd):
    f=lambda O: act_w(Wd,O); dy=settle_dy(f, Ol); pg=Ol[:,8]-dy
    df=pd.DataFrame(dict(ep=epl, cx=Ol[:,0], cy=Ol[:,1], g2cx=Ol[:,7], pg=pg, rec=rec)).groupby('ep').mean()
    return df
tb=settle_table(Wbase); t1=settle_table(V1); t2=settle_table(V2)
print('corr(pg, cx): base %.2f V1 %.2f V2 %.2f | corr(pg, g2cx): V1 %.2f | corr(pg, cy): base %.2f V1 %.2f V2 %.2f' % (
    np.corrcoef(tb.pg,tb.cx)[0,1], np.corrcoef(t1.pg,t1.cx)[0,1], np.corrcoef(t2.pg,t2.cx)[0,1], np.corrcoef(t1.pg,t1.g2cx)[0,1],
    np.corrcoef(tb.pg,tb.cy)[0,1], np.corrcoef(t1.pg,t1.cy)[0,1], np.corrcoef(t2.pg,t2.cy)[0,1]))
worst = t1.pg.abs().sort_values(ascending=False).index[:6]
print(pd.DataFrame(dict(cx=t1.cx[worst], cy=t1.cy[worst], g2cx=t1.g2cx[worst], pg_base=tb.pg[worst], pg_V1=t1.pg[worst], pg_V2=t2.pg[worst], rec=tb.rec[worst])).round(4))
grid=np.linspace(-0.03,0.03,13)
for e in worst[:3]:
    O=Ol[epl==e][:1]
    for Wd,lab in [(Wbase,'base'),(V1,'V1')]:
        v=[vlat(act_w(Wd, move_arm(O,(0,d))))[0,1] for d in grid]
        print('ep %d %-4s vy vs arm dy:' % (e,lab), np.round(v,4))
```