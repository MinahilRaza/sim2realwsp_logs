HYPOTHESIS: Robot0's joint controller is underdamped in the target (kp = 50, ζ ≈ 0.5). Linear velocity damping on robot0's outputs (s = 0.85, c = −1.93) restores the trained one-step response in every phase except joint 1 during the reach, where its command is saturated. That joint needs an extra speed cap that only acts at speeds above the trained ones.

The one-step emulation check shows V1 halves robot0's mismatch with the trained response in every phase on both environments' states: e.g. grasp 0.0205 → 0.0096, lift 0.0161 → 0.0067, hold 0.0077 → 0.0023 rad/s. The exception is joint 1 in the reach, which stays at 0.045. Scaling joint 1 by 0.28 (V2) fixes the reach but triples joint 1's error in the grasp, lift and hold (e.g. lift 0.007 → 0.031). Both limiters with linear slopes at low speed (D1, D2) are also worse than V1 outside the reach. So the joint-1 cap must be essentially inactive at the speeds joint 1 has after the reach. I'll use a smooth "dead-zone" shape, −K·(v − v0·tanh(v/v0)), which grows like v³ below v0 and like K·v above it. First I'll confirm from the training data that joint 1 stays below about 0.1 rad/s outside the reach. Then I'll run three such limiters (v0 = 0.08–0.12, K = 10–12, below the discrete-time stability limit of a slope of about 16) on top of V1 in the reach model. Success would be robot0's path deviation and settling distance moving close to the ideal (single-digit to low-teens mm) without one-step damage in the later phases.

```python
v1tr=np.abs(tr['obs'][:,:,41])
for nm,(a_,b_) in phases.items():
    print('train |v1| %-11s mean %.3f 95pct %.3f 99pct %.3f max %.3f'%(nm, v1tr[:,a_:b_].mean(), *np.percentile(v1tr[:,a_:b_],[95,99,100])))
def candL(o, v0, K, s1=0.851):
    z=zfun(W0,o); a=np.clip(z,-1,1); v=o[:,40:47]; s=np.full(7,0.851); s[1]=s1
    f=-1.93*v; f[:,1]+=lim(v[:,1],v0,K); a[:,0:7]=np.clip(s*z[:,0:7]+f,-1,1); return a
for nm,(v0,K) in [('L v0=.12 K=12',(0.12,12)),('L v0=.10 K=12',(0.10,12)),('L v0=.08 K=10',(0.08,10))]:
    SO,SA=sim_batch_f(lambda o: candL(o,v0,K),O0_all,(0.525,1.05),NS); metrics2(SO,nm)
    row=[]
    for ph,(a_,b_) in phases.items():
        o=tg['obs'][:,a_:b_].reshape(-1,119).astype(np.float64); v=o[:,40:47]
        vref=AL_T*v+BE_T*np.clip(zfun(W0,o),-1,1)[:,0:7]; vc=AL_G*v+BE_G*candL(o,v0,K)[:,0:7]
        row.append('%s j1 %.4f'%(ph,np.abs(vc-vref)[:,1].mean()))
    print('    one-step target-states:', ' | '.join(row))
```