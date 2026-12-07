HYPOTHESIS: The target cube is larger and heavier; besides the hover sag (fixed by A+B+D), the policy's lateral approach has a ~36 % proportional tracking error plus a ≈+0.5 cm constant bias along the finger axis because its lateral command blends a relative (gripper-to-cube) term with an absolute pull toward y ≈ −1.5 cm; the same pull anchors the arm while holding, so the pull should be reduced only partially while the relative term's gain is raised moderately (the relative gain improves tracking without affecting hover stiffness).

With the reference set to the hover mean, the compressed-pull candidates no longer add any hover push (hover vy equals the base's own +0.01 at the recorded positions) and keep a negative stiffness down to f≈0.4 (−0.005…−0.0065/cm, equilibrium within +1.5–2.6 cm), while the settle slope falls to 0.17 (f=0.4) or 0.26 (f=0.6). Since the relative (g2c) gain k enters the tracking ratio (kA+C)/(kA+fB) but not the hover stiffness fB−C, a moderate k together with f≈0.4–0.6 should give both; I also want to know where the base's own +0.01 hover push comes from (A, B or D). I will evaluate (f,k) combinations with the settle predictor, hover profile, and approach saturation, and check the push source.

```python
def gain_g2c_y(Wd_in, k):
    W0n = Wd_in['W0'].copy(); b0n = Wd_in['b0'].copy()
    # perceived g2c_y = k * g2c_y (about zero): x8' = (k*g2c - mu)/sd = k*x8 + (k-1)*mu/sd
    b0n += W0n[:,8]*(k-1)*mu[8]/sd[8]; W0n[:,8] *= k
    return with_edit(W0n, b0n)
# source of base hover push
WA = with_edit(antisym_fingers(W0o), load_original('b0')); WAB = build(S_OPEN, True)
for lab,Wd in [('orig',Worig),('A',WA),('A+B',WAB),('A+B+D',Wbase)]:
    print('%-6s target hover vy %+.4f  train hover vy %+.4f' % (lab, vlat(act_w(Wd,O_hover_tg))[:,1].mean(), vlat(act_w(Wd,O_hover_tr))[:,1].mean()))
print()
cands2 = {}
for f,k in [(0.5,1.0),(0.4,1.0),(0.6,1.3),(0.5,1.3),(0.4,1.3),(0.5,1.5)]:
    Wd = compress_abs_lateral(Wbase, f); Wd = gain_g2c_y(Wd, k) if k!=1.0 else Wd; cands2['f=%.1f k=%.1f' % (f,k)] = Wd
for lab,Wd in cands2.items():
    score_settle(Wd, lab)
    pr_tr = hover_profile(Wd,O_hover_tr); pr_tg = hover_profile(Wd,O_hover_tg)
    A2=act_w(Wd,Oap); sat=(np.abs(A2[:,:7])>0.98).mean(0)
    print('      hover profile train %s | target %s | approach sat j0 %.3f j2 %.3f j3 %.3f | approach vy corr g2c_y %.2f' % (np.round(pr_tr,4), np.round(pr_tg,4), sat[0], sat[2], sat[3], np.corrcoef(vlat(A2)[:,1],Oap[:,8])[0,1]))
```