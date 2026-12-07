HYPOTHESIS: the target's gripper responds differently to the close command, visible only after the first real closing event (about step 80-100).

The previous attempt used a too-strict tolerance and picked the first close at step 1, where the policy emits a stray positive gripper value at start. I'll restrict to the real closing (first a7 > 0.3 after step 50) and use tolerance 1e-3 for action divergence, then print finger kinematics around that event for several matched episodes.

```python
def show_close(e, n=14):
    a = A_tr[e,:,7]
    t0 = 50 + np.argmax(a[50:]>0.3)
    dif = np.where(np.abs(A_tr[e]-A_tg[e]).max(1)>2e-3)[0]
    tdiv = dif[0] if len(dif) else 999
    print(f'ep{e} first close step {t0}, first action divergence (>2e-3) {tdiv}')
    for t in range(t0-3, min(t0+n, tdiv+3)):
        print(t, 'a7', A_tr[e,t,7].round(3), A_tg[e,t,7].round(3),
              '| q56', O_tr[e,t,56].round(4), O_tg[e,t,56].round(4), '| q57', O_tr[e,t,57].round(4), O_tg[e,t,57].round(4),
              '| v56', O_tr[e,t,58].round(4), O_tg[e,t,58].round(4), '| v57', O_tr[e,t,59].round(4), O_tg[e,t,59].round(4))
for e in [15,1,3,9]:
    show_close(e)
```