HYPOTHESIS: The target cube is larger and heavier; besides the hover sag (fixed by A+B+D), the policy's lateral approach has a ~36 % proportional tracking error plus a ≈+0.4 cm constant bias along the finger axis, because its lateral command weights the arm's own absolute displacement more than the cube's; removing the absolute-y pull and the bias should centre the descent and avoid fingertip-on-cube collisions.

L04 removes the systematic offset (per-episode mean −0.2 cm, worst 1.07 cm vs 1.73 cm for the base) and brings all four recorded collision episodes to a predicted offset+extent of 3.2–3.7 cm (safe), but the predictor still shows per-episode residuals up to ~1 cm (eps 0, 3, 7, 8, 11, 19), which would leave those cases marginal (4.2–4.5 cm) if real. I need to know whether this residual is structure the policy really has (e.g. dependence on cube x, descent height or yaw) or predictor error: I will compare, for the base weights, the per-episode predicted offsets with the recorded ones (predictor error scale), and correlate the L04 residuals with cube x, cube y, g2c_z and yaw across the 100 training episodes.

```python
# predictor error scale for base (per-episode median prediction vs recorded settle offset)
rec_ep = tr.set_index('ep').g2cy
err = (sb_tr - rec_ep.loc[sb_tr.index]); print('base per-episode predictor error: mean %+.3f cm sd %.3f cm max %.3f' % (err.mean()*100, err.std()*100, err.abs().max()*100))
# L04 residual structure (train)
df = pd.DataFrame(dict(pg=sl_tr, pg_base=sb_tr, rec=rec_ep.loc[sl_tr.index]))
for c in ['cx','cy','rel','g2cz_on','hs','off_p']: df[c]=tr.set_index('ep')[c].loc[df.index]
df['g2cz_late'] = pd.Series(Ol[:,9]).groupby(epl).mean().loc[df.index]
for c in ['cx','cy','rel','g2cz_on','g2cz_late','hs','off_p']:
    print('corr(L04 settle, %-9s) = %+.2f   corr(base predictor error, %s) = %+.2f' % (c, np.corrcoef(df.pg, df[c])[0,1], c, np.corrcoef(err.loc[df.index], df[c])[0,1]))
Xf = np.c_[np.ones(len(df)), df.cx-df.cx.mean(), df.cy-df.cy.mean()]
coef = np.linalg.lstsq(Xf, df.pg, rcond=None)[0]; print('L04 settle = %.4f + %.3f*(cx-mean) + %.3f*(cy-mean); resid sd %.4f (raw sd %.4f)' % (coef[0],coef[1],coef[2],(df.pg-Xf@coef).std(), df.pg.std()))
print(df.sort_values('pg').iloc[np.r_[0:4,-4:0]][['pg','pg_base','rec','cx','cy','rel','g2cz_late']].round(4))
```