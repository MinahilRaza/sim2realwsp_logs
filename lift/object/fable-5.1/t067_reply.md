HYPOTHESIS: The target cube is larger and heavier; besides the hover sag (fixed by A+B+D), the policy's lateral approach has a ~36 % proportional tracking error plus a ≈+0.4 cm constant bias along the finger axis because its lateral command blends a relative (gripper-to-cube) term with an absolute pull toward y ≈ −1.5 cm; the same absolute pull anchors the arm while holding, so it must be removed only on the approach pathway, not globally.

Typo (W2 instead of W2_); rerunning the per-unit decomposition of the absolute-y pull in descent vs hover states to see whether descent-pull and hover-anchor units are dissociable.

```python
def per_unit_abs_contrib(Wd, O):
    x, pre0, h0, pre1, h1, out = policy_forward(Wd, O)
    W0_, W1_, W2_ = Wd['W0'], Wd['W1'], Wd['W2']
    q = O[:,10:17]
    Weff = np.stack([W0_[:,10+j]/sd[10+j] - W0_[:,17+j][None,:]*np.sin(q[:,j])[:,None]/sd[17+j] + W0_[:,24+j][None,:]*np.cos(q[:,j])[:,None]/sd[24+j] for j in range(7)], 2)  # (n,256,7)
    dpre_abs = Weff @ Jp[:,1] + (W0_[:,46]/sd[46])[None,:]
    dh0 = (1-h0**2)*dpre_abs
    g1 = (1-h1**2)
    Wout = 0.05*(J[1,:] @ W2_[:7,:])
    dvy_dh0 = (g1*Wout[None,:]) @ W1_
    return dvy_dh0*dh0*0.01
Cd = per_unit_abs_contrib(Wbase, Od[::2]); Ch_tr = per_unit_abs_contrib(Wbase, O_hover_tr[::5]); Ch_tg = per_unit_abs_contrib(Wbase, O_hover_tg[::3])
cd = Cd.mean(0); ch = np.concatenate([Ch_tr,Ch_tg]).mean(0)
print('linearised absolute-y pull: descent total %.4f (measured -0.018) | hover total %.4f (measured ~ -0.019)' % (cd.sum(), ch.sum()))
print('corr of per-unit contributions descent vs hover: %.2f' % np.corrcoef(cd, ch)[0,1])
order_ = np.argsort(cd)
print('top descent-pull units: ', order_[:12], np.round(cd[order_[:12]],4), ' hover contrib:', np.round(ch[order_[:12]],4))
order_h = np.argsort(ch)
print('top hover-anchor units:', order_h[:12], np.round(ch[order_h[:12]],4), ' descent contrib:', np.round(cd[order_h[:12]],4))
cs_d = np.cumsum(np.sort(cd))/cd.sum(); cs_h = np.cumsum(np.sort(ch))/ch.sum()
print('units for 80%% of descent pull: %d ; of hover anchor: %d' % (np.searchsorted(cs_d,0.8)+1, np.searchsorted(cs_h,0.8)+1))
sel = (cd < -0.0004) & (ch > -0.0002)
print('units cd<-0.0004 & ch>-0.0002: n=%d, descent sum %.4f, hover sum %.4f' % (sel.sum(), cd[sel].sum(), ch[sel].sum()))
sel2 = (cd < -0.0002) & (ch > -0.0001)
print('units cd<-0.0002 & ch>-0.0001: n=%d, descent sum %.4f, hover sum %.4f' % (sel2.sum(), cd[sel2].sum(), ch[sel2].sum()))
print('positive (anti-pull) units: descent sum %.4f hover sum %.4f' % (cd[cd>0].sum(), ch[ch>0].sum()))
```