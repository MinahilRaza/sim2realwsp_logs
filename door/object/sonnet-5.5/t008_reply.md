HYPOTHESIS: The handle's own dynamics (spring, damping or friction) differ in the target, so the handle moves differently even before the gripper touches it, and it then rebounds before the door swings open.

In run 4 the first divergence in episode 0 came with the gripper 0.115 m from the handle while the handle angle was already -0.010. The handle therefore moves on its own, and a handle or door property would explain the divergence. I'll print the early handle and hinge time series for train and target, along with the first diverging fields in each episode. If the target handle motion differs before any contact, that supports a changed handle or door property.

```python
for e in range(8):
    jd = np.abs(O_tg[e]-O_tr[e]).max(1)
    t0 = int(np.argmax(jd>1e-6))
    dd = O_tg[e,t0]-O_tr[e,t0]
    top = np.argsort(-np.abs(dd))[:6]
    print(f"ep{e} first obs diff(>1e-6) at t={t0}; d={np.linalg.norm(O_tr[e,t0,10:13]):.3f} h={O_tr[e,t0,13]:.4f} hinge={O_tr[e,t0,6]:.4f} grip={O_tr[e,t0,60]:.3f}")
    print('   top diffs:', [(names[i], float('%.2e'%dd[i])) for i in top])
    print('   action diff at t0-1:', np.abs(A_tg[e,t0-1]-A_tr[e,t0-1]).max(), ' at t0:', np.abs(A_tg[e,t0]-A_tr[e,t0]).max())
for e in [0,1]:
    print('ep',e)
    for t in list(range(0,30,3))+list(range(30,70,5)):
        print(t, 'TR h=%.5f hg=%.5f d=%.3f | TG h=%.5f hg=%.5f d=%.3f'%(O_tr[e,t,13],O_tr[e,t,6],np.linalg.norm(O_tr[e,t,10:13]),O_tg[e,t,13],O_tg[e,t,6],np.linalg.norm(O_tg[e,t,10:13])))
```