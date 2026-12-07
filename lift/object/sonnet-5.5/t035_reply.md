HYPOTHESIS: the premature closing at a stall is triggered by the joint-velocity pattern (replacing it with pre-stall values drops a_grip by 0.47). The policy reads "hand has stopped moving" as "arrived at the cube", and in the target the hand now also stops 3.2 cm above the cube centre because the fingertips are resting on the cube top.

The "stopped and near" detector was trained with stops near the cube centre. A stop at 3.2 cm only happens in the target (collisions are 3% in training). The position side of that detector can be made steeper without touching the velocity weights, by amplifying the g2c z reading about the proper closing height. This is the same trick as for y, except that z has no side effect on lateral behaviour. Next I'll test it offline. For several pivots and gains, I'll compute: (a) a_grip on the stalled states (should drop below zero); (b) P(a_grip > 0) by distance bin on the non-stalled pre-close states of both environments (should stay close to the original for dist < 0.02); (c) the policy's commanded vertical motion in the descent and where it goes to zero (the z set-point), to see whether the final hand height shifts.

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
mu9 = NORM['obs_mean'][9]; s9 = sd[9]
def W_scale_z(Wd, m, p):
    Wn={k:v.copy() for k,v in Wd.items()}
    Wn['W0'][:,9] = m*Wd['W0'][:,9]
    Wn['b0'] = Wd['b0'] + Wd['W0'][:,9]*(m-1)*(mu9-p)/s9
    return Wn
# check equivalence
Ot=o_tg[:2,60:90].reshape(-1,60); O2=Ot.copy(); O2[:,9]=-0.01+1.5*(Ot[:,9]+0.01)
print('equivalence', np.abs(policy_act(W_scale_z(Wo,1.5,-0.01),Ot)-policy_act(Wo,O2)).max())
stall_states = np.array([o_tg[e,t] for e,ts in stall_t.items() for t in range(ts+1,ts+7)])
S_tg = pre_close_states(o_tg, [e for e in range(20) if e not in stall_t]); S_tr = pre_close_states(o_tr, [e for e in range(100) if e not in (18,67,84)])
def z_set_point(Wt, O):   # root of commanded z (mm/step) over g2c z perturbation, for states near grasp (dist<0.02)
    out=[]
    for o1 in O:
        f=lambda g: (lambda ob: (jac(ob[0,10:17])@(0.05*policy_act(Wt,ob)[0,:7]))[2]*1000)(np.where(np.arange(60)==9, g, o1)[None].astype(float))
        gs=np.linspace(-0.05,0.03,33); fs=np.array([f(g) for g in gs]); r=[brentq(f,gs[i],gs[i+1]) for i in range(32) if fs[i]*fs[i+1]<0]
        out.append(min(r,key=lambda x:abs(x-o1[9])) if r else np.nan)
    return np.array(out)
near = S_tr[(-S_tr[:,9]<0.02)][::40]
configs = [('orig',1,0)] + [('m%.1f p%.3f'%(m,p),m,p) for p in (-0.015,-0.01,-0.005) for m in (1.3,1.6)]
print('config | stall a_grip mean | P(a>0) non-stalled tg: d[0.03,0.04) [0.02,0.03) [0.01,0.02) [0,0.01) | train same | z set-point (g2c z root) mean at near states | descent cmd_z mm/step')
for nm,m,p in configs:
    Wc = Wo if nm=='orig' else W_scale_z(Wo,m,p)
    sa = policy_act(Wc,stall_states)[:,7].mean()
    def P(S):
        d=-S[:,9]; return [ (policy_act(Wc,S[(d>=lo)&(d<hi)])[:,7]>0).mean() for lo,hi in [(0.03,0.04),(0.02,0.03),(0.01,0.02),(0.0,0.01)] ]
    zs = np.nanmean(z_set_point(Wc, near[:20]))
    Dz = Dd_tr[::10]; cz_ = cmd_y_and_grip(Wc,Dz)[0][:,2].mean()
    print('%-12s | %+.3f | %s | %s | %.4f | %.2f'%(nm, sa, np.round(P(S_tg),3), np.round(P(S_tr),3), zs, cz_))
```