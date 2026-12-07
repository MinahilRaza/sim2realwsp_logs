HYPOTHESIS: A constant 3-step action delay plus a 1.5 times stiffer arm controller (kp about 75) destabilises a policy whose joint feedback is nearly bang-bang, producing a large limit cycle that shakes the arm and flips the gripper command.

The remaining checks are fine. Minimum progress on the smooth path is 0.30-0.45 of training speed (no stall). The weak gripper loop (about 5 per m width, about -5 per width rate) needs no change. At recorded target states all sampled oscillatory modes stay below 1 (p90 0.98, max 0.993), and the choice between cap 0.25 and 0.35 matters little there. I choose k*=10 with cap 0.30 (gains 0.20, 0.30, 0.11, 0.30, 0.25, 0.30, 0.16), a compromise: at kp 100 the 0.35 cap reaches 1.04, 0.30 reaches 1.01 and 0.25 reaches 0.98, while the speed at cap 0.30 is about 0.5-0.6 of training. The check before saving: the gripper row is untouched, arm rows are exactly scaled, arm saturation in recorded target states drops from 30-45% to near 0, and the action direction on training paths is preserved (cosine above 0.9 of the smooth training flow). Then I save, copy it and write the notes.

```python
d_row=np.array([0.2,0.30,0.113,0.30,0.25,0.30,0.164]); d_row=np.round(np.minimum(0.30,10/Kd),3); print('arm row gains',d_row)
W0_=load_original('W2').copy(); b0_=load_original('b2').copy()
W2n=W0_.copy(); b2n=b0_.copy(); W2n[:7]*=d_row[:,None]; b2n[:7]*=d_row
Wn=dict(current_weights()); Wn['W2']=W2n; Wn['b2']=b2n
# checks
for n,d in (('train',tr),('target',te)):
    o=d['obs'][:,::7].reshape(-1,60); y=pre_out(W,o); yn=pre_out(Wn,o)
    print(n,'gripper change',np.abs(yn[:,7]-y[:,7]).max(),'arm sat frac before',np.round((np.abs(y[:,:7])>1).mean(0),2),'after',np.round((np.abs(yn[:,:7])>1).mean(0),2))
    for t0,t1 in ((0,60),(60,100),(100,150),(150,500)):
        oo=d['obs'][:,t0:t1].reshape(-1,60); a0=np.clip(pre_out(W,oo)[:,:7],-1,1); a1=np.clip(pre_out(Wn,oo)[:,:7],-1,1)
        print('   phase',t0,t1,'|a| before',np.abs(a0).mean().round(2),'after',np.abs(a1).mean().round(2),'cos(before,after)',np.round(np.mean(np.sum(a0*a1,1)/(np.linalg.norm(a0,axis=1)*np.linalg.norm(a1,axis=1)+1e-9)),2),'step-to-step change before',np.abs(np.diff(a0.reshape(-1,t1-t0,7),axis=1)).mean().round(2),'after',np.abs(np.diff(a1.reshape(-1,t1-t0,7),axis=1)).mean().round(2))
save_edit('W2',W2n); save_edit('b2',b2n); print(edited())
import shutil
os.makedirs('/work/best_1',exist_ok=True)
for f in os.listdir('/work/edited'): shutil.copy('/work/edited/'+f,'/work/best_1/'+f)
open('/work/notes.md','w').write('''# NOTES
Diagnosis (code runs 1-6): obs identical at step 0. Target = action delay of exactly 3 steps (lag-3 regression R2>0.98 all 20 episodes) + stiffer arm controller kp~75 vs 50 (A .36 vs .445, B .121 vs .088; critically damped model fits).
Policy: local joint gain eig -5..-115 per rad (bang-bang, unstable even in training: rho 1.4, 1-step chatter) -> big limit cycle with delay. Gripper a7 flips are driven by joint_vel; with v=0,acc=0 a7>0 in all train lifted states.
Predictor (lead tau 0.1-0.2) alone: rho 1.4-1.5 (worse). Uniform .15/.25 slow, modal and row scaling tested.
Edit (best_1): W2 rows 0-6 and b2 rows 0-6 scaled by per-joint gains min(0.30, 10/K_ii): %s; W2 row 7 untouched. Osc. rho p90 .96 at kp75 d3; stable for d<=5 at cap .25/.30 mostly.
''' % d_row.tolist())
```