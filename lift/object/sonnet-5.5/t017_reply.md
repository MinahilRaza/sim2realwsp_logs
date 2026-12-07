HYPOTHESIS: the larger target cube lowers the lift height partly through the wider finger-width reading; payload or grasp geometry may contribute.

The block crashed because of my own bug. At step 0 the gripper starts nearly closed (width 0.042), so my "first step with width below 0.07" is always step 0 and every episode was skipped. The gripper opens by about step 20. I'll search for the closing time only after step 40 and rerun the same lift-timeline comparison.

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=4, suppress=True)
def aligned(o, a, eps, T=60):
    out=[]
    for e in eps:
        w = o[e,:,56]-o[e,:,57]
        tc = 40 + np.argmax(w[40:]<0.07)
        if w[tc]>=0.07 or tc+T>=500: continue
        sl = slice(tc-5, tc+T)
        Js = np.array([jac(q) for q in o[e,sl,10:17]])
        cz_cmd = np.einsum('ni,ni->n', Js[:,2,:], 0.05*a[e,sl,:7])*1000
        out.append((o[e,sl,47], o[e,sl,2], cz_cmd, o[e,sl,56]-o[e,sl,57], o[e,sl,9], o[e,sl,7], tc))
    return out
A_tr = aligned(o_tr,a_tr,good_tr); A_tg = aligned(o_tg,a_tg,good_tg)
print('n eps used', len(A_tr), len(A_tg), ' mean close time TR %.1f TG %.1f'%(np.mean([x[6] for x in A_tr]), np.mean([x[6] for x in A_tg])))
def avg(A,k): return np.mean([x[k] for x in A],0)
rel = list(range(-5,55,3))
print('t_rel        ', np.array(rel))
for k,nm in [(0,'eef z'),(1,'cube z'),(3,'width'),(4,'g2c z'),(5,'g2c x')]:
    print('TR',nm, avg(A_tr,k)[[r+5 for r in rel]])
    print('TG',nm, avg(A_tg,k)[[r+5 for r in rel]])
def smooth(x,n=4): return np.convolve(x, np.ones(n)/n, mode='valid')
c_tr = smooth(avg(A_tr,2)); c_tg = smooth(avg(A_tg,2))
print('commanded z mm/step (4-step avg) TR', c_tr[::3]); print('commanded z mm/step (4-step avg) TG', c_tg[::3])
```