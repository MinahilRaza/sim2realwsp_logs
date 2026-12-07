HYPOTHESIS: the larger target cube lowers the lift height partly through the wider finger-width reading, but the width dependence in the training data is weak, so some other effect, such as payload or grasp geometry, contributes too. I need the timeline of the lift itself.

Run 15 gives mixed evidence. In training, hold height barely depends on width (slope -0.27 m/m over 89 episodes, and 76 of them are aligned grasps at 0.0416 m). At comparable widths of 0.044-0.050 m, the target hand rests 5 mm lower (0.857 vs 0.862). Other features that differ in the target are the gripper-to-cube x offset in the hold and the cube size and mass. I'll compare the lift timeline aligned at the closing time (first step with width below 0.07 m): eef z, cube z, and the commanded vertical displacement, smoothed over four steps because the actions chatter.

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=4, suppress=True)
def aligned(o, a, eps, T=60):
    out=[]
    for e in eps:
        w = o[e,:,56]-o[e,:,57]
        tc = np.argmax(w<0.07)
        if tc==0 or tc+T>=500: continue
        sl = slice(tc-5, tc+T)
        Js = np.array([jac(q) for q in o[e,sl,10:17]])
        cz_cmd = np.einsum('ni,ni->n', Js[:,2,:], 0.05*a[e,sl,:7])*1000
        out.append((o[e,sl,47], o[e,sl,2], cz_cmd, o[e,sl,56]-o[e,sl,57], o[e,sl,9], o[e,sl,7]))
    return out
good_tr = [e for e in range(100) if s_tr[e,200:].mean()>0.95 and (o_tr[e,200:,56]-o_tr[e,200:,57]).mean()<0.045]
good_tg = [e for e in range(20) if s_tg[e,200:].mean()>0.95 and (o_tg[e,200:,56]-o_tg[e,200:,57]).mean()<0.056]
print('n clean train', len(good_tr), 'target', len(good_tg), good_tg)
A_tr = aligned(o_tr,a_tr,good_tr); A_tg = aligned(o_tg,a_tg,good_tg)
def avg(A,k): return np.mean([x[k] for x in A],0)
def smooth(x,n=4): return np.convolve(x, np.ones(n)/n, mode='valid')
rel = list(range(-5,55,3))
print('t_rel      ', np.array(rel))
for k,nm in [(0,'eef z'),(1,'cube z'),(3,'width'),(4,'g2c z'),(5,'g2c x')]:
    print('TR',nm, avg(A_tr,k)[[r+5 for r in rel]])
    print('TG',nm, avg(A_tg,k)[[r+5 for r in rel]])
c_tr = smooth(avg(A_tr,2)); c_tg = smooth(avg(A_tg,2))
print('commanded z mm/step (4-step avg) TR', c_tr[::3]); print('commanded z mm/step (4-step avg) TG', c_tg[::3])
print('n eps used', len(A_tr), len(A_tg))
```