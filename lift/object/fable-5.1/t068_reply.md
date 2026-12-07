HYPOTHESIS: The target cube is larger and heavier; besides the hover sag (fixed by A+B+D), the policy's lateral approach has a ~36 % proportional tracking error plus a ≈+0.5 cm constant bias along the finger axis because its lateral command blends a relative (gripper-to-cube) term with an absolute pull toward y ≈ −1.5 cm; the same pull anchors the arm while holding, so tracking accuracy and hover stiffness trade off and the pull should be reduced only partially (and its set point centred) rather than removed.

The per-unit decomposition shows the descent pull and the hover anchor are carried by the same hidden units (corr 0.91), so no unit-selective removal is possible; with linear input pathways, tracking ratio r and hover stiffness s are tied (s ∝ 1−r), and L04 (r≈1) must be replaced by a compromise. I will therefore build candidates that compress the absolute-y pull by a fraction f (eef_y and lateral joint direction) about a reference taken from the hover states (so that the frozen part of the pull equals its typical hover value and produces no constant push while holding), and quantify for each f: descent settle slope/constant (predictor, train+target), hover lateral command at recorded states, hover stiffness and the push across ±3 cm whole-system shifts; the constant bias will then be centred with the finger-gated cube shift. The candidate to adopt should have slope ≤ ~0.2 with clearly negative hover stiffness and |hover vy| comparable to the base.

```python
O_ref_h = np.concatenate([O_hover_tr, O_hover_tg]).mean(0)
def compress_abs_lateral(Wd_in, f, axis=1, O_ref=O_ref_h, q_lin=None):
    """Perceived absolute lateral position (eef_axis and joint-space direction Jp[:,axis]) compressed toward the reference by factor f:
    response to absolute displacement scaled by f, reference state unchanged. cos/sin linearised at q_lin."""
    W0n = Wd_in['W0'].copy(); b0n = Wd_in['b0'].copy()
    q_lin = O_ref[10:17] if q_lin is None else q_lin
    ie = 45+axis
    b0n += W0n[:,ie]*(1-f)*(O_ref[ie]-mu[ie])/sd[ie]; W0n[:,ie] *= f
    Weff = np.stack([W0n[:,10+j]/sd[10+j] - W0n[:,17+j]*np.sin(q_lin[j])/sd[17+j] + W0n[:,24+j]*np.cos(q_lin[j])/sd[24+j] for j in range(7)],1)
    c = Weff @ Jp[:,axis]
    dW = np.outer((1-f)*c, J[axis,:])
    for j in range(7):
        W0n[:,10+j] -= dW[:,j]*sd[10+j]; b0n += dW[:,j]*(O_ref[10+j]-mu[10+j])
    return with_edit(W0n, b0n)
def hover_profile(Wd, Oh):
    return [vlat(act_w(Wd,cube_and_arm(Oh,d)))[:,1].mean() for d in [-0.03,-0.015,0,0.015,0.03]]
cands = {'base': Wbase}
for f in [0.6, 0.4, 0.25, 0.0]:
    cands['f=%.2f' % f] = compress_abs_lateral(Wbase, f)
for lab,Wd in cands.items():
    score_settle(Wd, lab)
    pr_tr = hover_profile(Wd,O_hover_tr); pr_tg = hover_profile(Wd,O_hover_tg)
    print('      hover vy vs whole-system shift [-3,-1.5,0,1.5,3cm]: train %s | target %s' % (np.round(pr_tr,4), np.round(pr_tg,4)))
```