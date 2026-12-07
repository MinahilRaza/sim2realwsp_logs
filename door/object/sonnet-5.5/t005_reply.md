Matched episodes are bit-identical until a first divergence step that varies by episode (19, 61, 43, 24, 51, 19). The action differs at the same step the observation first differs. So the environment change only shows up in some situations, not from step 0, and it is not a global change in robot dynamics. Next I'll look at which observation fields differ at the first divergence and what the arm and handle are doing at that moment. I also want to see whether the divergence coincides with a contact event or with a particular phase.

```python
fnames = names
for e in range(8):
    jd = np.abs(O_tg[e]-O_tr[e]).max(1)
    t0 = int(np.argmax(jd>1e-6))
    dd = O_tg[e,t0]-O_tr[e,t0]
    top = np.argsort(-np.abs(dd))[:6]
    print(f"ep{e} first obs diff(>1e-6) at t={t0}; d={np.linalg.norm(O_tr[e,t0,10:13]):.3f} h={O_tr[e,t0,13]:.3f} hinge={O_tr[e,t0,6]:.3f} grip={O_tr[e,t0,60]:.3f}")
    print('   top diffs:', [(fnames[i], float('%.2e'%dd[i])) for i in top])
    # also check t0-1 : actions equal?
    print('   action diff at t0-1:', np.abs(A_tg[e,t0-1]-A_tr[e,t0-1]).max(), ' at t0:', np.abs(A_tg[e,t0]-A_tr[e,t0]).max())
    print('   handle_to_eef xyz at t0 (train):', O_tr[e,t0,10:13], ' a7 at t0-1:', A_tr[e,t0-1,7])
```