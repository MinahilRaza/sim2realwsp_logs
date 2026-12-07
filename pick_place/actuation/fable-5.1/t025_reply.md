HYPOTHESIS: the policy closes the gripper when it perceives low joint velocities (its "arrived" cue) and uses velocity feedback for the arm; the target arm's velocity response is only ≈0.62× of training for the same commands (2-step dead time, half stiffness), so the cue fires too early and the coordination breaks.

The surrogate reproduces the qualitative phenomenon (training plant: close at 1–12 cm, mostly near 5 cm; target plant: close at 8–18 cm above the carton) but it is too slow in absolute terms (close at step 94–152 instead of 49–98 in training) and the eef path error is 3–6 cm, so the plant model is probably under-estimating the response. I will check the open-loop plant fidelity: drive each fitted plant with the recorded action sequences and compare simulated vs recorded joint velocities (magnitude ratio) and integrated joint positions; if the fitted gains are biased I will refit the plant with a cleaner model (e.g. without the velocity-autoregressive term, or on data from the first steps where actions are saturated and the response is unambiguous).

```python
for name, env, ir in [('train', tr, ir_tr), ('target', tg, ir_tg)]:
    rat=[]; qerr=[]
    for e in range(20):
        a=env['actions'][e,:,:7]; vs=sim_v(ir,a); vr=env['obs'][e,:,35:42]
        rat.append(np.abs(vs[5:]).mean(0)/np.abs(vr[5:]).mean(0))
        qs=env['obs'][e,0,14:21]+np.cumsum(np.vstack([np.zeros(7),(vs[1:]+vs[:-1])/2*0.05]),0)
        qerr.append(np.abs(qs-env['obs'][e,:,14:21]).mean(0))
    print(name, 'mean|v| sim/rec per joint', np.round(np.mean(rat,0),3), '| mean |q err| rad', np.round(np.mean(qerr,0),3))
# look at joint 1 train ep0: recorded vs sim velocities over first 40 steps
a=tr['actions'][0,:,:7]; vs=sim_v(ir_tr,a)
print('rec v1', np.round(jv_tr[0,:40:3,1],3)); print('sim v1', np.round(vs[:40:3,1],3))
print('rec v3', np.round(jv_tr[0,:40:3,3],3)); print('sim v3', np.round(vs[:40:3,3],3))
print('a1', np.round(a[:40:3,1],2)); print('a3', np.round(a[:40:3,3],2))
```