HYPOTHESIS: the larger target cube shifts the policy's closing decision. Premature gripper closing is 6 times more frequent in the target (25% vs 4%), and hold collapses are about 2.6 times more frequent (27% vs 10%). These are two separate failure mechanisms, and both need a fix.

Premature closing is significantly more frequent (5/20 against 4/100), and when it happens in training the success rate is only 50%. I'll characterise the closing decision as a function of the distance of the hand above the cube centre, comparing P(a_grip > 0) and mean a_grip in training and target. If the target curve is shifted horizontally by about 3.5 mm, the cube-z reading is the cause. If the shift is something else, I'll look further. Only the gripper command's sign matters for the integrator model, so I'll also report how often the sign flips under the cube-z and gripper-to-cube-z correction, in the 8 steps before each closing.

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
def descent_states(o, a, eps, tmin=30):
    rows=[]
    for e in eps:
        w = o[e,:,56]-o[e,:,57]
        tc = tmin+np.argmax(w[tmin:]<0.075)
        # use steps before first closing (width still ~open)
        sl = np.arange(tmin, tc+1)
        for t in sl:
            rows.append((e, t, -o[e,t,9], o[e,t,47]-0.80, o[e,t,2]-0.80, a[e,t,7], np.hypot(o[e,t,7],o[e,t,8])))
    return np.array(rows)
D_tr = descent_states(o_tr,a_tr,range(100)); D_tg = descent_states(o_tg,a_tg,range(20))
bins = np.arange(0.0,0.07,0.005)
print('dist(m)    train: n  P(a>0) mean a   | target: n P(a>0) mean a')
for lo,hi in zip(bins[:-1],bins[1:]):
    m1=(D_tr[:,2]>=lo)&(D_tr[:,2]<hi); m2=(D_tg[:,2]>=lo)&(D_tg[:,2]<hi)
    f=lambda D,m: (m.sum(), (D[m,5]>0).mean() if m.any() else np.nan, D[m,5].mean() if m.any() else np.nan)
    a1=f(D_tr,m1); a2=f(D_tg,m2)
    print('[%.3f,%.3f) %5d %.2f %+.2f | %4d %.2f %+.2f'%(lo,hi,*a1,*a2))
# sign-flip analysis on 8 steps before closing for target eps
flips=[]; 
for e in range(20):
    w=o_tg[e,:,56]-o_tg[e,:,57]; tc=40+np.argmax(w[40:]<0.075)
    sl=np.arange(tc-8,tc+1); Oe=o_tg[e,sl]
    b=policy_act(W,Oe)[:,7]
    O2=Oe.copy(); O2[:,2]-=0.0036; O2[:,9]-=0.0036
    c=policy_act(W,O2)[:,7]
    flips.append((e, (b>0).sum(), (c>0).sum()))
print('ep, #positive a_grip in 9 steps before close: original vs both-corrected'); print(np.array(flips).T)
```