HYPOTHESIS: The target cube is larger and heavier; besides the hover sag (fixed by A+B+D), the policy's lateral approach has a ~36 % proportional tracking error plus a ≈+0.4 cm constant bias along the finger axis because its lateral command blends a relative (gripper-to-cube) term with an absolute pull toward y ≈ −1.5 cm; the same absolute pull anchors the arm while holding, so it must be removed only on the approach pathway, not globally.

Confirmed: with the absolute pull removed everywhere (L04) the hover loses its anchor (whole-system stability +0.0035/cm, i.e. slightly unstable, and a steady −y push), whereas any partial removal keeps the anchor but barely improves tracking; with purely linear input pathways, perfect tracking (C = B) and hover stiffness (B − C > 0) are the same quantity, so the resolution must come from the network's own nonlinearity. The hidden units carrying the absolute-y pull during the descent may not be the same units that provide the anchor in hover (tanh units saturate differently per phase). I will compute, per hidden unit, the linearised contribution of the absolute-y pathways (eef_y column + lateral joint direction) to the lateral command in descent states versus hover states; if the two profiles are dissociable, I can remove the absolute pull only from descent-dominant units and keep the hover anchor.

```python
def per_unit_abs_contrib(Wd, O):
    """Per hidden unit i: contribution to d vy / d(arm y displacement via absolute inputs: eef_y + joints along Jp[:,1])."""
    x, pre0, h0, pre1, h1, out = policy_forward(Wd, O)
    W0_, W1_, W2_ = Wd['W0'], Wd['W1'], Wd['W2']
    # absolute-input part of d pre0 / d dy (per unit, per state), using q columns + cos/sin exact linearisation at each state's q
    q = O[:,10:17]
    Weff = np.stack([W0_[:,10+j]/sd[10+j] - W0_[:,17+j][None,:]*np.sin(q[:,j])[:,None]/sd[17+j] + W0_[:,24+j][None,:]*np.cos(q[:,j])[:,None]/sd[24+j] for j in range(7)], 2)  # (n,256,7)
    dpre_abs = Weff @ Jp[:,1] + (W0_[:,46]/sd[46])[None,:]            # (n,256) per unit dy=1m
    dh0 = (1-h0**2)*dpre_abs                                          # (n,256)
    # downstream gain from h0_i to vy: dvy/dh0 = J_y-row of (0.05 * W2 @ diag(1-h1^2) @ W1)
    g1 = (1-h1**2)                                                    # (n,256)
    Wout = 0.05*(J[1,:] @ W2[:7,:])                                    # (256,) maps h1 -> vy
    dvy_dh0 = (g1*Wout[None,:]) @ W1_                                  # (n,256): sum_k Wout_k g1_k W1[k,i]
    contrib = dvy_dh0*dh0                                              # (n,256)
    return contrib*0.01   # per cm
Cd = per_unit_abs_contrib(Wbase, Od[::2]); Ch_tr = per_unit_abs_contrib(Wbase, O_hover_tr[::5]); Ch_tg = per_unit_abs_contrib(Wbase, O_hover_tg[::3])
cd = Cd.mean(0); ch = np.concatenate([Ch_tr,Ch_tg]).mean(0)
print('linearised absolute-y pull: descent total %.4f (measured -0.018) | hover total %.4f (measured arm-g2c ~ -0.019)' % (cd.sum(), ch.sum()))
print('corr of per-unit contributions descent vs hover: %.2f' % np.corrcoef(cd, ch)[0,1])
order_ = np.argsort(cd)
print('top descent-pull units (most negative cd): ', order_[:12], np.round(cd[order_[:12]],4), ' their hover contrib:', np.round(ch[order_[:12]],4))
order_h = np.argsort(ch)
print('top hover-anchor units (most negative ch):', order_h[:12], np.round(ch[order_h[:12]],4), ' their descent contrib:', np.round(cd[order_h[:12]],4))
# how concentrated: cumulative share
cs_d = np.cumsum(np.sort(cd))/cd.sum(); cs_h = np.cumsum(np.sort(ch))/ch.sum()
print('units needed for 80%% of descent pull: %d ; of hover anchor: %d' % (np.searchsorted(cs_d,0.8)+1, np.searchsorted(cs_h,0.8)+1))
# dissociation: units with strong descent pull but weak hover anchor
sel = (cd < -0.0004) & (ch > -0.0002)
print('units cd<-0.0004 & ch>-0.0002: n=%d, their descent sum %.4f, hover sum %.4f' % (sel.sum(), cd[sel].sum(), ch[sel].sum()))
```