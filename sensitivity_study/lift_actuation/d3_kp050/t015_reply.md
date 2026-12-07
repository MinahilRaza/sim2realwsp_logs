HYPOTHESIS: The target delays every action (arm and gripper) by 3 steps (150 ms) and halves the joint controller stiffness (kp about 25 instead of 50, still critically damped). The loop gain of the lateral/wrist joints (j0, j2, j4, j6) is too high for that delay, so they enter a limit cycle (period 13–16 steps) that makes the gripper close prematurely above the cube and knock it.

The alternatives separate clearly. The predictor-only fix is bad, with ρ ≈ 1.2 in the target and 2.4 in training. Lateral rows ×0.3 alone gives 0.93/0.96, and adding sagittal ×0.75 gives 0.92/0.95. That last combination stays ≤ 1.00 for a 5-step delay and for kp ×0.35, and it also lowers the training chatter (p90 from 1.51 to 0.88). Cutting all rows by 0.3 is the most damped, but it would unsaturate the descent drive of j1/j3 and bend the learned path, so I prefer not to use it. Before saving I state the offline check on all 120 episodes: (1) arm action signs unchanged and gripper row identical, (2) j1/j3 stay near saturation in the approach, (3) ρ<1 in ≥95% of sampled states for the target model, (4) the recorded limit-cycle RMS lateral command drops to about the training level. I will compute these for the candidate without saving.

```python
SC=np.where(np.isin(range(7),LAT),0.30,0.75)
def edit_gain(W,SC):
    Wn={k:v.copy() for k,v in W.items()}
    for j in range(7): Wn['W2'][j]*=SC[j]; Wn['b2'][j]*=SC[j]
    return Wn
W_o={n:load_original(n).copy() for n in NAMES}
W_A=edit_gain(W_o,SC)
def act(W,o): return np.clip(out_raw(W,o.reshape(-1,60).astype(float)).reshape(o.shape[:-1]+(8,)),-1,1)
for nm,D in [('train',tr),('target',tg)]:
    a0=act(W_o,D['obs']);a1=act(W_A,D['obs'])
    print(nm,'recorded vs recomputed max diff',np.abs(a0-D['actions']).max(),'sign agreement',(np.sign(a0)==np.sign(a1)).mean((0,1)),'gripper diff',np.abs(a0[...,7]-a1[...,7]).max())
    for lab,sl in [('approach 20-70',slice(20,70)),('grasp 70-130',slice(70,130)),('late 130-500',slice(130,500))]:
        print('  ',lab,'|a| rms orig',np.sqrt((a0[:,sl,:7]**2).mean((0,1))),'edit',np.sqrt((a1[:,sl,:7]**2).mean((0,1))),'sat frac j1,j3 orig',(np.abs(a0[:,sl][...,[1,3]])>.98).mean((0,1)),'edit',(np.abs(a1[:,sl][...,[1,3]])>.98).mean((0,1)))
# stale-sign evidence: executed command at t (issued t-3) vs what policy wants at t
w=slice(20,110)
for nm,D,k in [('train k=0',tr,0),('target k=3',tg,3)]:
    A=D['actions'][:, :,:7]; now=A[:,20:110]; ex=A[:,20-k:110-k]; print(nm,'frac executed sign != wanted sign',(np.sign(now)!=np.sign(ex)).mean((0,1)))
def pooled(W,D,E,ts,mod): return np.array([rho_osc(Amat(*[k[:7] for k in gains(W,D['obs'][e,t].astype(float))],mod,list(range(7)))) for e in E for t in ts])
for lab,D,E,ts in [('train all',tr,range(0,100,2),[25,45,65,85,105,130,200,400]),('target all',tg,range(20),[25,45,65,85,105,130,200,400])]:
    for wn,Wx in [('orig',W_o),('edit',W_A)]:
        r=pooled(Wx,D,E,ts,mod_tg); q=pooled(Wx,D,E,ts,mod_tr); print(lab,wn,'target-model rho med/p95/frac>1',np.median(r),np.percentile(r,95),(r>1).mean(),'| train-model',np.median(q),np.percentile(q,95),(q>1).mean())
open('/work/notes.md','w').write("""# Notes
- Diagnosis: target = 3-step action delay (R2 peak k=3, arm+gripper) and kp ~halved (decay .4348->.565, gain .0876->.048, acc coef 2.8->1.33). No mass/gripper change (payload resid ~0, gripper profile identical shifted 3).
- Lateral loop (j0,2,4,6; Kq -40..-130) unstable in target (rho 1.06-1.12, period ~13); sagittal (1,3,5) stable.
- Predictor-only (Kv+=T*Kq) worse (rho 1.2). Candidate A: W2,b2 rows lat x0.30, sag x0.75.
""")
```