HYPOTHESIS: the policy uses low joint velocity as its cue that the hand has arrived at the carton and closes the gripper; in the target the arm moves slower (2-step dead time + half stiffness, ≈0.6–0.75× velocity for the same commands), so the cue fires while the hand is still 7–14 cm above the carton, and the closing fingers push the carton over or miss it.

The counterfactuals are decisive: multiplying the joint_vel inputs by 1.5–2 on target states at the premature close flips the gripper command from +0.1…−0.3 to −0.5…−1.0 (open) in 18–20 of 20 episodes, and scaling training velocities by 0.5 before the real close flips the command from −0.8 to +0.9 (premature close); joint_acc scaling has little effect. So the velocity→gripper pathway is the causal link. Now I quantify how much slower the target arm's velocities are for the same command history (feeding recorded training action sequences through both fitted plant models), and check how the velocity-norm "arrival" cue looks at the close moments in both environments, to choose the compensation factor for a velocity-input rescaling edit on W0.

```python
# effective velocity gain ratio: drive both fitted plant models with recorded training action sequences
def sim_v(ir, a):  # a: [T,7] -> v: [T,7]
    T=a.shape[0]; v=np.zeros((T,7)); K=ir.shape[1]-1
    for t in range(T-1):
        inp = sum(ir[:,1+k]*a[t-k] for k in range(K) if t-k>=0)
        v[t+1] = ir[:,0]*v[t] + inp
    return v
ratios=[]; ratios_rms=[]
for e in range(0,100,5):
    a = tr['actions'][e,:,:7]
    v1 = sim_v(ir_tr, a); v2 = sim_v(ir_tg, a)
    ratios.append(np.abs(v2).mean(0)/np.abs(v1).mean(0)); ratios_rms.append(v2.std(0)/v1.std(0))
print('mean|v| ratio target/train for same action seq, per joint:', np.round(np.mean(ratios,0),3), 'avg', np.round(np.mean(ratios),3))
print('rms ratio:', np.round(np.mean(ratios_rms,0),3))
# also check fitted-model fidelity on training: corr of simulated v with recorded
e=3; v1=sim_v(ir_tr, tr['actions'][e,:,:7]); print('fit corr train ep3 per joint', np.round([np.corrcoef(v1[5:,j], jv_tr[e,5:,j])[0,1] for j in range(7)],2))
v2=sim_v(ir_tg, tg['actions'][e,:,:7]); print('fit corr target ep3 per joint', np.round([np.corrcoef(v2[5:,j], jv_tg[e,5:,j])[0,1] for j in range(7)],2))
# velocity norm cue at the close moments
def vnorm(env,e,t): return np.linalg.norm(env['obs'][e,t,35:42]/sig[35:42])
print('train: normalised |v| at sustained close:', np.round([vnorm(tr,e,int(dtr.t_close[e])) for e in range(20)],2))
print('train: normalised |v| 10 steps before close:', np.round([vnorm(tr,e,max(int(dtr.t_close[e])-10,0)) for e in range(20)],2))
print('target: normalised |v| at premature close:', np.round([vnorm(tg,e,int(dtg.t_close[e])) for e in range(20)],2))
```