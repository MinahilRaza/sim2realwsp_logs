HYPOTHESIS: the finger-width input shifts by about 8 mm in the target because the cube is larger (width 0.050-0.054 m when closed on it, against 0.042-0.045 m). The policy reads this shifted width during the hold phase, and the arm actions it produces settle the hand about 8 mm lower, so the cube hovers near the 0.84 m success threshold.

Two things from this run. The arm actions alternate in sign from step to step (lag-1 autocorrelation of -0.4 to -0.9), so they should be judged by their mean over a few steps, not step by step. The forward kinematics of the Panda matches `eef_pos` exactly up to a constant base offset (-0.561, 0, 0.919), so I can compute the end-effector Jacobian. I'll use it to convert the action change caused by the width shift (and by the cube z shift) into end-effector motion, calibrated on how far the hand moves per unit action during the recorded approach.

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=4, suppress=True)
BASE = np.array([-0.561, 0., 0.919])
def eef_fk(q): return fk(q) + BASE
def jac(q, eps=1e-5):
    J = np.zeros((3,7))
    for i in range(7):
        dq = np.zeros(7); dq[i]=eps
        J[:,i] = (eef_fk(q+dq)-eef_fk(q-dq))/(2*eps)
    return J
# calibration: during approach (t=60..80) in train, eef displacement per step vs J@(0.05*a)
ratios=[]
for e in range(20):
    for t in range(60,80):
        q = o_tr[e,t,10:17]; J=jac(q)
        pred = J@(0.05*a_tr[e,t,:7])
        act = o_tr[e,t+1,45:48]-o_tr[e,t,45:48]
        ratios.append((pred, act))
P=np.array([r[0] for r in ratios]); A=np.array([r[1] for r in ratios])
for k,nm in enumerate('xyz'):
    print(nm, 'actual/pred slope %.3f  corr %.3f'%((P[:,k]*A[:,k]).sum()/(P[:,k]**2).sum(), np.corrcoef(P[:,k],A[:,k])[0,1]))
# hold-phase observations (target), effect of width shift on commanded eef motion
Wc = current_weights()
O = o_tg[hold_mask(s_tg)]
base = policy_act(Wc, O)
def ee_effect(O, dO_fn):
    O2 = dO_fn(O.copy())
    da = policy_act(Wc, O2)-base
    Js = np.array([jac(q) for q in O[:,10:17]])
    dx = np.einsum('nij,nj->ni', Js, 0.05*da[:,:7])
    return da.mean(0), dx.mean(0)*1000  # mm per step of commanded displacement
def shift_w(d):
    def f(O):
        O[:,56]+=d/2*(-1); O[:,57]+=d/2; return O
    return f
for d in [-0.002,-0.004,-0.006,-0.008,-0.010]:
    da,dx = ee_effect(O, shift_w(d))
    print('width shift %+.3f: d grip %.3f, commanded eef shift mm/step (x,y,z) %s'%(d, da[7], dx))
# train hold obs with width shift +8mm (what the policy would do given target-like width)
Otr = o_tr[hold_mask(s_tr)]
b_tr = policy_act(Wc, Otr)
for d in [0.004,0.008]:
    O2=Otr.copy(); O2[:,56]+=d/2; O2[:,57]-=d/2
    da = policy_act(Wc,O2)-b_tr
    Js = np.array([jac(q) for q in Otr[::10,10:17]])
    dx = np.einsum('nij,nj->ni', Js, 0.05*da[::10,:7]).mean(0)*1000
    print('TRAIN hold obs, width +%.3f: d grip %.3f, d eef mm/step %s'%(d, da[:,7].mean(), dx))
```