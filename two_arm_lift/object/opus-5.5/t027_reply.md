HYPOTHESIS: The target pot's body is larger (rim/handles +2.8 cm higher, handles 1.4 cm further out; mass ~unchanged). The policy's approach descent is an open-loop, roughly constant-rate "program" that ignores object height and stops only on contact. In the taller-pot environment the open fingertips therefore reach rim height ~2.8 cm earlier relative to the outward progress and jam on the rim. The lift also stops at about the training absolute handle height, leaving the bottom marginal.

The free-space model reproduces the training approach accurately (rim metric 4.5/6.6 cm vs 4.4/6.4 cm recorded) and predicts 1.4/3.5 cm for the target. Without contact, the training policy also keeps descending past the handle after step 30, so the stop at the bar is contact-driven, not computed. The fix therefore has to modulate the descent drive itself, either by how strongly it acts or by making it read the pot height. To find where that drive lives I'll attribute robot0's and robot1's commanded vertical motion to individual second-layer units: contribution_k = 0.05·J_z(q)·W2[:,k]·h1_k, averaged over training approach states (steps 5–25), compared with the hold phase. A small set of units dominating the approach descent but not the hold would give a targeted lever.

```python
def unit_contrib(O, r, comp=2):
    x, pre0, h0, pre1, h1, out = policy_forward(Wo, O)
    q = O[:, 19+50*r:26+50*r]
    J = jac6(q, fkp[r])[:, :3, :]  # (N,3,7)
    # pot-frame direction
    if comp==2: d = np.tile(np.array([0,0,1.0]), (len(O),1))
    else:
        d = unit_out(O, r)
    Jd = np.einsum('ni,nij->nj', d, J)  # (N,7)
    W2r = Wo['W2'][8*r:8*r+7]  # (7,256)
    c = 0.05*np.einsum('nj,jk->nk', Jd, W2r)*h1  # (N,256)
    cb = 0.05*(Jd@Wo['b2'][8*r:8*r+7])
    return c, cb, out
Oa = Ro[:, 5:26].reshape(-1,119); Oh = Otr[m_hold][::40]
for r in [0,1]:
    ca, cba, _ = unit_contrib(Oa, r); ch, cbh, _ = unit_contrib(Oh, r)
    ma, mh = ca.mean(0)*1000, ch.mean(0)*1000
    order = np.argsort(ma)
    print(f'robot{r}: approach total vertical (pre-clip) mm', (ca.sum(1).mean()*1000+cba.mean()*1000).round(1), ' bias part', (cba.mean()*1000).round(1),
          ' | hold total', (ch.sum(1).mean()*1000+cbh.mean()*1000).round(1))
    print('  most descending units in approach: unit, approach contrib, hold contrib')
    for k in order[:12]: print('   ', k, ma[k].round(2), mh[k].round(2))
    print('  sum of top-12 descending', ma[order[:12]].sum().round(1), ' sum of all negative', ma[ma<0].sum().round(1), ' all positive', ma[ma>0].sum().round(1))
```