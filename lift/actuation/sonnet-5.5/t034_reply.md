HYPOTHESIS: the delayed (2-step) and softer plant makes the policy's joint-level feedback loop unstable or marginal in the wrist and redundant joints. Reducing the output gain of those joints (rows 0, 2, 4, 5, 6 of W2 and b2, factor 0.6) is the repair that works in the loop model, while the alternative edits do not stabilise it.

Loop comparison with edited-network Jacobians (approach | grasp | hold at kp 25): rows ×0.6 gives 0.885 | 0.952 | 0.963 against 1.026 | 0.954 | 0.99 originally. Acc removal gives 0.984 | 0.942 | 1.02, restoring the acc magnitude 1.107 | 0.985 | 1.001, halving velocity inputs 1.042 | 0.983 | 1.015, and anticipation 1.056–1.088 | 0.964–0.985 | 1.037–1.052; none of these is reliably stable. I'll save the row-gain edit, check it offline for collateral changes (which recorded situations change and by how much, joints 1, 3 and the gripper must be identical), check the training-env loop, and write notes and a backup.

```python
import shutil, os
g=np.array([0.6,1,0.6,1,0.6,0.6,0.6])
W_A=make_W(g)
save_edit('W2',W_A['W2'].astype(W_orig['W2'].dtype)); save_edit('b2',W_A['b2'].astype(W_orig['b2'].dtype))
print("edited:",edited())
Wc=current_weights()
# 1) which recorded situations change: mean |delta action| (clipped actions) by phase for target & train
def phase_masks(O):
    d=np.linalg.norm(O[:,:,7:10],axis=2); f=O[:,:,56]; t=np.arange(500)[None,:]
    return {"far approach (d>0.06)":(f>0.0385)&(d>0.06)&(t<250),"near approach (d<=0.06)":(f>0.0385)&(d<=0.06)&(t<250),
            "closing (0.022<f<0.0385)":(f<=0.0385)&(f>0.022)&(O[:,:,2]<0.835)&(t<300),"lifted/hold (cube z>0.835)":(O[:,:,2]>0.835)&(t>=100)}
for nm,O in (("TARGET",O_tg),("TRAIN",O_tr)):
    flat=O.reshape(-1,60); a0=np.clip(act(Wd,flat),-1,1).reshape(O.shape[0],500,8); a1=np.clip(act(Wc,flat),-1,1).reshape(O.shape[0],500,8)
    print(nm,"mean |delta clipped action| per dim by phase:")
    for pn,m in phase_masks(O).items():
        print(f"  {pn:28s} n={m.sum():6d}", np.abs(a1-a0)[m].mean(0).round(3), " mean|a_orig| wrist:",np.abs(a0[m][:,[0,2,4,5,6]]).mean().round(2))
# 2) train env loop (kp50, delay0) with edited net vs orig
print("train-env loop osc |eig| (approach|hold): orig", [loop_eig_W(W_orig,ph,50,delay=0) if False else None for ph in ()])
def loop_eig_train(W,phase):
    S=sub_states_tr[phase]; Jp=jac_obs_W(W,S,list(pos_idx))
    Kq=(Mmaps[phase].T@Jp)[:,:7].T; Kv=jac_obs_W(W,S,list(range(31,38)))[:,:7].T; Ka=jac_obs_W(W,S,list(range(38,45)))[:,:7].T
    ev=np.linalg.eigvals(build_loop(Kq,Kv,Ka,np.sqrt(50),0)); return round(float(np.abs(ev).max()),3)
sub_states_tr={"app":S_app_tr[rng2.choice(len(S_app_tr),1200,replace=False)],"hold":S_hold_tr[rng2.choice(len(S_hold_tr),1200,replace=False)]}
print("train-env loop max|eig| (kp50, delay0): orig", {ph:loop_eig_train(W_orig,ph) for ph in ("app","hold")}, " edited", {ph:loop_eig_train(Wc,ph) for ph in ("app","hold")})
os.makedirs('/work/best_1',exist_ok=True); shutil.copytree('/work/edited','/work/best_1',dirs_exist_ok=True)
open('/work/notes.md','w').write("""# NOTES
## Diagnosis (runs 1-33)
- Target env = all 8 action dims applied with 2-step delay (arm dq=0 at t=0,1; gripper finger starts moving t=4 vs t=2) + softer arm (plant model fit: critically damped tracking of q+0.05A, best kp~25 vs 50; one-step rmse 1.1e-4 vs 1.0e-4 in train).
- Policy's joint-level feedback (|dA/dq|~11-14/rad, vel ~2 /(rad/s), acc ~0.13) is unstable/marginal with delay: linear loop |eig| approach 1.026 (period 13.7), hold 0.986 (period 7.8); observed spectral peaks 14.3 / 7.5 steps. Train loop stable (0.94 hold).
- Slow-oscillation index of wrist/redundant actions: target 0.346 vs train 0.130. Oscillation of joint 2 vel feeds a7 trigger: closing triggers at dist 0.031 vs 0.022 (eef z +9mm) -> higher grasp (cube-eef z offset -0.009 vs -0.001 in successes); failures have offset < -0.024 or miss.
## Edit 1 (best_1): W2/b2 rows 0,2,4,5,6 x0.6 (output-gain rescale). Loop (kp25|35): approach .885|.934, grasp .952|.951, hold .963|.967 (orig 1.026|1.081, .954|.993, .99|1.08).
## Alternatives (loop eig): acc->0 .984/.942/1.02; acc x2.4 1.107/.985/1.001; vel x0.5 1.042/.983/1.015; anticipation q+tau v 1.056-1.088/.964-.985/1.037-1.052 (worse).
""")
```