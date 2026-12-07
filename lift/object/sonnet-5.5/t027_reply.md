HYPOTHESIS: the heavier, larger target cube makes the policy's position-feedback law settle about 5-6 mm lower in the hold (no integral action), which pushes the cube close to the 0.84 m threshold. Separately, the +3.5 mm cube-height readings raise the early-closing rate.

Layer-1 unit 125 is an almost ideal native gate: its mean activation maps to a gate of about 0.000-0.002 for t = 8-70, rises through the closing, and is about 0.93-1.0 in the hold in both environments (worst case in the approach: 95th percentile 0.18). I'll build both candidate edits as local weight copies, without saving yet.
- E1 shifts the cube_pos z and gripper_to_cube z readings by -3.5 mm through b0 only. Check: the number of positive a_grip commands during descent, and the unchanged approach.
- E2 adds a joint-action bias d = κ·(Δm·g/2.5)·J_z gated by unit 125, written as W2[:,125] += d/2 and b2 += d/2. I'll use Δm = 0.041 kg, taken from the fit in run 23. Check: the effective (clipped) shift of the mean joint action in the target hold window, the implied shift of the commanded vertical motion, and the predicted new equilibrium height using the measured gain of 0.62 mm/step per mm.

```python
import numpy as np, copy
np.set_printoptions(linewidth=250, precision=4, suppress=True)
W0o = load_original('W0'); b0o = load_original('b0'); W1o=load_original('W1'); b1o=load_original('b1'); W2o=load_original('W2'); b2o=load_original('b2')
Wo = dict(W0=W0o,b0=b0o,W1=W1o,b1=b1o,W2=W2o,b2=b2o)
sd = np.sqrt(NORM['obs_var']+NORM['epsilon'])
def make_E1(Wd, delta=0.0035):
    Wn = {k:v.copy() for k,v in Wd.items()}
    # x' = (z - delta - mu)/sd = x - delta/sd  ->  b0 -= W0[:,j]*delta/sd_j
    for j in (2,9):
        Wn['b0'] = Wn['b0'] - Wd['W0'][:,j]*delta/sd[j]
    return Wn
def make_E2(Wd, kappa=1.0, dm=0.041, unit=125, J_z=None):
    Wn = {k:v.copy() for k,v in Wd.items()}
    d = np.zeros(8); d[:7] = kappa*dm*9.81/2.5*J_z
    Wn['W2'][:,unit] += d/2; Wn['b2'] += d/2
    return Wn, d
# E1 check
W_E1 = make_E1(Wo)
# verify E1 equals input shift exactly (on random target obs)
Otest = o_tg[:3,:50].reshape(-1,60)
O2 = Otest.copy(); O2[:,2]-=0.0035; O2[:,9]-=0.0035
print('E1 equivalence max|diff|', np.abs(policy_act(W_E1,Otest)-policy_act(Wo,O2)).max())
# E1 effect on descent a_grip: P(a>0) by true distance bin, target orig vs E1, vs train orig
Dt = D_tg
idx_states = []
for e in range(20):
    w=o_tg[e,:,56]-o_tg[e,:,57]; tc=30+np.argmax(w[30:]<0.075)
    for t in range(30,tc+1): idx_states.append((e,t))
Od = np.array([o_tg[e,t] for e,t in idx_states]); distd = -Od[:,9]
a_orig = policy_act(Wo,Od)[:,7]; a_E1 = policy_act(W_E1,Od)[:,7]
print('dist bin | target orig P(a>0) | target E1 P(a>0) | train orig P(a>0)')
for lo,hi in [(0.015,0.02),(0.02,0.025),(0.025,0.03),(0.03,0.035),(0.035,0.04)]:
    m=(distd>=lo)&(distd<hi); mt=(D_tr[:,2]>=lo)&(D_tr[:,2]<hi)
    print('[%.3f,%.3f) %.3f  %.3f  %.3f   (n=%d)'%(lo,hi,(a_orig[m]>0).mean(),(a_E1[m]>0).mean(),(D_tr[mt,5]>0).mean(), m.sum()))
# E2 sizing
qh = np.mean([o_tg[e,300,10:17] for e in good_tg],0); Jz = jac(qh)[2]
for kappa in [1.0,1.5]:
    W_E2, d = make_E2(Wo, kappa, J_z=Jz)
    Oh = PS_tg['hold']
    a0 = policy_act(Wo,Oh); a1 = policy_act(W_E2,Oh)
    dmean = (a1-a0).mean(0)
    Js = np.array([jac(q) for q in Oh[::5,10:17]])
    dcmd = np.einsum('nij,nj->ni', Js, 0.05*(a1-a0)[::5,:7]).mean(0)*1000
    print('kappa',kappa,'d=',d[:7],'\n   effective mean dA (clipped, target hold):',dmean[:7],' gate mean', ((1+policy_forward(Wo,Oh)[4][:,125])/2).mean())
    print('   commanded shift mm/step (x,y,z):',dcmd,' => predicted equilibrium rise %.1f mm (gain 0.62/mm)'%(dcmd[2]/0.62))
```