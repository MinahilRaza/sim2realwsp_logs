HYPOTHESIS: The target robot0 joint impedance controller has about half the damping on joints 0–3 and 5, while wrist joints 4 and 6 lose less. The linear damping compensation sits inside the action clip, so wherever the policy saturates a joint (z > 1), that joint over‑speeds and robot0 overshoots its handle.

The joint‑5 residual has the same cause as joint 1. During the reach, joint 5's pre‑clip command is above 1 in 83 % of steps (mean |z| 1.38). In training, the clip caps its speed at about 0.154 rad/s. Under G1 in the target model it reaches 0.22 rad/s, because clip(0.851·z − 1.93·v) at z ≈ 1.4 settles near 0.156·z instead of 0.154·clip(z). Joint 6 also saturates often (60 %, with 38 % above 2), but its heavy passive damping keeps its top speed low. The principled form of the fix is a speed governor on every joint the policy saturates. In training, |a| ≤ 1 bounds each joint's speed at a top value set by that joint's own training damping. I will compute these top speeds per joint and compare four functional variants in both environment models: G1, G1 with a joint‑5 governor, governors on all joints at their training top speeds, and a plain joint‑5 row scale. I will also measure one‑step agreement with the intended next velocity on recorded training states by phase. A clear reduction of the joint‑5 error in the reach, without a worse one‑step error in the contact phases, would justify adding the joint‑5 governor.

```python
def vtop(z): E=disc(50,z); return 0.05*E[1,2]/(1-E[1,1])
VTOP_TR = np.array([vtop(z) for z in ZTR0]); VTOP_TG = np.array([vtop(z) for z in ZTG0])
print('train top speed per joint', VTOP_TR.round(3), '| target (unclipped a=1)', VTOP_TG.round(3))
def gact(o, sv, cv, govj, v0v, K=12.0, W=None):
    z=zfun(Worig if W is None else W,o); a=np.clip(z,-1,1); v=o[:,40:47]
    f=cv*v
    for j in govj: f[:,j]+=lim(v[:,j],v0v[j],K)
    a[:,0:7]=np.clip(sv*z[:,0:7]+f,-1,1); return a
V0c = np.full(7, 0.154)
s5=sG1.copy(); s5[5]=0.6
CANDS = {
 'G1 (gov j1)': lambda o: gact(o,sG1,cG1,[1],V0c),
 'G1+gov j5': lambda o: gact(o,sG1,cG1,[1,5],V0c),
 'G1+gov all(vtop)': lambda o: gact(o,sG1,cG1,range(7),VTOP_TR),
 'G1+gov 0,2,3,5': lambda o: gact(o,sG1,cG1,[0,1,2,3,5],V0c),
 'G1 + s5=0.6': lambda o: gact(o,s5,cG1,[1],V0c),
}
# one-step check on recorded training states (all 100 eps x 500 steps)
Otr = tr['obs'].reshape(-1,119).astype(np.float64); Atr_rec = tr['actions'].reshape(-1,16)
Etr_pj = np.stack([disc(50,zz) for zz in ZTR0],-1); Etg_pj = np.stack([disc(50,zz) for zz in ZTG0],-1)
def onestep(a_cand, O=Otr, Aint=Atr_rec):
    v=O[:,40:47]; q=O[:,19:26]
    vi=Etr_pj[1,1]*v+Etr_pj[1,2]*0.05*Aint[:,0:7]; qi=q+Etr_pj[0,1]*v+Etr_pj[0,2]*0.05*Aint[:,0:7]
    vc=Etg_pj[1,1]*v+Etg_pj[1,2]*0.05*a_cand[:,0:7]; qc=q+Etg_pj[0,1]*v+Etg_pj[0,2]*0.05*a_cand[:,0:7]
    return np.abs(vc-vi).mean(1), np.abs(qc-qi).mean(1)
tt = np.tile(np.arange(500), 100)
ph = {'reach0-25': tt<25, 'grasp25-60': (tt>=25)&(tt<60), 'lift60-120': (tt>=60)&(tt<120), 'hold150+': tt>=150}
def report(name, fn):
    SOt,_ = sim_pj(fn, O0_all, ZTG0, ZR1); SOr,_ = sim_pj(fn, O0_all, ZTR0, ZR1)
    metrics3(SOt, 'TG '+name); metrics3(SOr, 'TR '+name)
    ev, eq = onestep(fn(Otr))
    print('   one-step |dv| mrad/s by phase:', {k: round(float(ev[m].mean()*1000),2) for k,m in ph.items()}, ' |dq| urad:', {k: round(float(eq[m].mean()*1e6),1) for k,m in ph.items()})
report('orig', lambda o: policy_act(Worig,o))
for k_, fn in CANDS.items(): report(k_, fn)
```