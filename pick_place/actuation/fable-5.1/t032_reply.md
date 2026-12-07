HYPOTHESIS: the policy closes the gripper when it perceives low joint velocities (its "arrived" cue) and uses velocity feedback for the arm; the target arm (2-step dead time + half stiffness) responds with only ≈0.62× the velocity for the same commands, so the cue fires too early and the coordination breaks.

The per-joint regression under-estimated the first-step response of joints 1 and 3 (0.043/0.071 vs the recorded 0.087, identical to the other joints) — the regression was biased by contact/carrying phases. Since robosuite's joint controller multiplies by the mass matrix, all joints share the same (A, B); the training data (first-step 0.087, steady state 0.159, geometric ratio) give ω = 7.07 (kp 50), and the target first-step 0.048 with increment ratio 0.58 gives ω = 5.0 (kp 25) after a 2-step delay. I will verify the joint-1 response in the target directly and then use the uniform theoretical plant in the surrogate, re-validating the closed-loop reproduction.

```python
for e in [2,7]:
    print('target ep',e,'a1', np.round(tg['actions'][e,:9,1],2), 'v1', np.round(tg['obs'][e,:9,36],4))
    print('   train ep',e,'a1', np.round(tr['actions'][e,:9,1],2), 'v1', np.round(tr['obs'][e,:9,36],4))
def AB_of(w, T=0.05): return np.tile([(1-w*T)*np.exp(-w*T), 0.05*w**2*T*np.exp(-w*T)], (7,1))
AB_tr2 = AB_of(7.07); AB_tg2 = AB_of(5.0)
print('AB train', np.round(AB_tr2[0],4), 'AB target', np.round(AB_tg2[0],4))
for name, env, AB, d in [('train', tr, AB_tr2, 0), ('target', tg, AB_tg2, 2)]:
    rat=[]; qerr=[]; r2=[]
    for e in range(20):
        a=env['actions'][e,:,:7]; vs=sim_v2(AB,a,d); vr=env['obs'][e,:,35:42]
        rat.append(np.abs(vs[5:]).mean(0)/np.abs(vr[5:]).mean(0)); r2.append(1-((vs-vr)**2).mean(0)/vr.var(0))
        qs=env['obs'][e,0,14:21]+np.cumsum(np.vstack([np.zeros(7),(vs[1:]+vs[:-1])/2*0.05]),0); qerr.append(np.abs(qs-env['obs'][e,:,14:21]).mean(0))
    print(name, 'mean|v| sim/rec', np.round(np.mean(rat,0),3), '| R2', np.round(np.mean(r2,0),3), '| mean|q err|', np.round(np.mean(qerr,0),4))
S_tr = Surrogate3(AB_tr2, 0, W); S_tg = Surrogate3(AB_tg2, 2, W)
print('ep | rec train (t,dz,dxy) | sur train | rec target | sur target | path err tr/tg')
r1,r2_ = validate(S_tr,S_tg)
```