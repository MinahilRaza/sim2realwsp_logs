HYPOTHESIS: the policy gates its sideways sweep past the handle on finger 1's opening reading (and velocity), assuming a symmetric gripper; the target's finger 0 lags or stalls, so the hand sweeps into the handle before finger 0 is open and then stalls.

The counterfactual shows the gating clearly. Making finger 1 look 1 sd less open (+0.01 m) removes about 10–11 mm/step from the commanded x sweep (base sweep +8 to +17 mm/step) and pushes a7 to keep opening (−0.2 to −0.35). Finger 0's reading has almost no effect (about −2 mm/step), so the policy is blind to finger 0. The target-specific stalls co-occur with finger 0 failing to open: stalled sweeps reach max q0 of only 0.030 vs 0.039 for completed ones. In free phases q0 ≈ −q1, so I can make the policy read finger 0 through the same pathway with the physical edit q1' = q1 − γ(q0 + q1). That is W0[:,61] ×(1−γ), W0[:,60] −= γ·w61·σ0/σ1, and a bias term. It is a no-op when the fingers are symmetric. The offline check has two parts: at training observations the edit should barely change actions in the free phases (s ≈ 0), and at the stalled target states (finger 0 lagging, s < 0) it should reduce the +x sweep and push a7 more negative. I'll compute both before saving anything.

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=4, suppress=True)
mu=NORM['obs_mean']; sg=np.sqrt(NORM['obs_var']+NORM['epsilon'])
print('clip_obs',NORM['clip_obs'],' sigma60,61',sg[60],sg[61],' mean60,61',mu[60],mu[61],' sigma62,63',sg[62],sg[63],' mean62,63',mu[62],mu[63])
def make_edit(gamma, gamma_v=0.0, base=None):
    W={n:np.array(load_original(n),dtype=np.float64) for n in NAMES}
    W0m=W['W0']; b0=W['b0']
    # position channel: q1' = q1 - gamma*(q0+q1)
    w61=W0m[:,61].copy(); w60=W0m[:,60].copy()
    W0m[:,61]=(1-gamma)*w61
    W0m[:,60]=w60-gamma*w61*sg[60]/sg[61]
    b0+= -gamma*w61*(mu[60]+mu[61])/sg[61]
    if gamma_v!=0.0:
        v1=W0m[:,63].copy(); v0=W0m[:,62].copy()
        W0m[:,63]=(1-gamma_v)*v1
        W0m[:,62]=v0-gamma_v*v1*sg[62]/sg[63]
        b0+= -gamma_v*v1*(mu[62]+mu[63])/sg[63]
    W['W0']=W0m; W['b0']=b0
    return W
# sanity: edited policy sees physical q1' as intended
Xs=O_tg[5,60:61].copy(); 
Wt=make_edit(0.5); 
Xm=Xs.copy(); Xm[:,61]=Xs[:,61]-0.5*(Xs[:,60]+Xs[:,61]); 
print('equivalence check (edited weights on raw obs vs original weights on modified obs):', np.abs(policy_act(Wt,Xs)-policy_act(W0,Xm)).max())
# (i) training obs: change in actions by phase
Ot=tr['obs']
phases=[(0,30),(30,60),(60,150),(150,260),(260,500)]
for gamma in [0.25,0.5,0.75]:
    We=make_edit(gamma)
    print('\ngamma',gamma,' TRAIN100: mean |d a| per joint(0..6), a7 by phase; frac sign(a7) changed')
    for lo,hi in phases:
        X=Ot[:,lo:hi].reshape(-1,64); a0=policy_act(W0,X); a1=policy_act(We,X)
        print('  t %3d-%3d |da| %s  sign-flip a7 %.3f  mean d a7 %+.3f'%(lo,hi,np.abs(a1-a0).mean(0).round(3),(np.sign(a1[:,7])!=np.sign(a0[:,7])).mean(),(a1[:,7]-a0[:,7]).mean()))
# (ii) stalled target states: sweep command change
def cart_cmd(a): return (0.05*a[:,:7])@J.T*1e3
stall={5:(50,100),14:(55,110),7:(55,100),9:(55,120)}
for gamma in [0.25,0.5,0.75,1.0]:
    We=make_edit(gamma); print('\ngamma',gamma,' TARGET stalled states (mm/step): base cart(x,y,z)/a7 -> edited')
    for e,(lo,hi) in stall.items():
        X=O_tg[e,lo:hi]; a0=policy_act(W0,X); a1=policy_act(We,X); s=(X[:,60]+X[:,61]).mean()
        print('  ep %2d t%d-%d mean s=q0+q1 %+.4f | base %s a7 %+.2f -> %s a7 %+.2f'%(e,lo,hi,s,cart_cmd(a0).mean(0).round(1),a0[:,7].mean(),cart_cmd(a1).mean(0).round(1),a1[:,7].mean()))
```