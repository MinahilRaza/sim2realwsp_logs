HYPOTHESIS: The target cube is larger and heavier; besides the hover sag (fixed by A+B+D), the policy's lateral approach has a ~36 % proportional tracking error in the cube's world-y (finger-axis) position because its lateral command weights the arm's own absolute displacement (−0.042/cm) more than the cube's displacement (+0.027/cm), so the arm settles at 64 % of the way from an effective home (y ≈ −1.5 cm) to the cube and fingers land on top of the wider cube for far-+y cubes.

The quasi-static settle predictor reproduces the recorded settle offsets of the original policy (pred mean 0.59 cm vs 0.56 cm recorded, corr 0.89, slope 0.39 vs 0.36), so I can use it to score lateral candidates offline. In hover, the arm-only pull (−0.041/cm) vs cube-only response (+0.025/cm) means amplifying the perceived cube displacement would also make the cube appear off-centre in the gripper while holding (vz sensitivity −0.005/cm, far larger than the 0.0004 hover lift command), so the cleaner lever is the other side: compress the arm's perceived absolute lateral position about its home (eef_y column, optionally the lateral joint direction), which weakens the "pull to home" that causes the proportional error while leaving the relative g2c pathway and the hover untouched. First I verify that the effective zero-offset reference equals the home eef y (which would mean the error is a pure home/cube blend and the compression reference is the home pose), then build the eef_y compression candidate and score it with the settle predictor on train and target late-descent states.

```python
ey_home = np.array([otr[i,0,46] for i in range(100)]); ex_home = np.array([otr[i,0,45] for i in range(100)])
cstar = tr.cy.mean() - 0.0147
print('home eef y mean %.4f sd %.4f | zero-offset cube y c* %.4f | cube y mean %.4f' % (ey_home.mean(), ey_home.std(), cstar, tr.cy.mean()))
print('home eef x mean %.4f sd %.4f | off_p = %.4f + 0.524*(cx-%.4f) -> zero at cx %.4f' % (ex_home.mean(), ex_home.std(), tr.off_p.mean(), tr.cx.mean(), tr.cx.mean() - tr.off_p.mean()/0.524))
# candidate: compress perceived eef_y about reference y_ref: ey' = y_ref + (ey-y_ref)*f  (f<1)
def compress_eef_y(Wd_in, f, y_ref):
    W0n = Wd_in['W0'].copy(); b0n = Wd_in['b0'].copy()
    w = W0n[:,46].copy()
    # x46' = (ey' - mu)/sd = f*x46 + ((1-f)*y_ref + f*mu - mu)/sd
    b0n = b0n + w*((1-f)*(y_ref - mu[46]))/sd[46]
    W0n[:,46] = w*f
    return with_edit(W0n, b0n)
Wbase = current_weights()   # A+B+D (saved)
yref = ey_home.mean()
Ol_tg=[]; 
for i,t in zip(dtg.ep, dtg.t):
    if not pd.isna(t): Ol_tg.append(otg[i,int(t)-8:int(t)-5])
Ol_tg=np.concatenate(Ol_tg)
def score_settle(Wd, label):
    f = lambda O: act_w(Wd, O)
    out=[]
    for O,lab in [(Ol,'train'),(Ol_tg,'target')]:
        dy = settle_dy(f, O); ok=~np.isnan(dy); pg = O[:,8]-dy
        slope, c = np.polyfit(O[ok,1], pg[ok], 1)
        out.append('%s: valid %d/%d settle g2c_y mean %+.4f sd %.4f max|.| %.4f slope %.3f' % (lab, ok.sum(), len(dy), pg[ok].mean(), pg[ok].std(), np.abs(pg[ok]).max(), slope))
    print('%-28s | ' % label + ' | '.join(out))
score_settle({'W0':load_original('W0'),'b0':load_original('b0'),**{k:load_original(k) for k in ['W1','b1','W2','b2']}}, 'original')
score_settle(Wbase, 'base A+B+D')
for f in [0.5, 0.3, 0.0]:
    score_settle(compress_eef_y(Wbase, f, yref), 'eef_y compress f=%.1f' % f)
```