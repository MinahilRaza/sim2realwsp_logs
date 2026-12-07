HYPOTHESIS: In the target environment robot0's gripper command slews at half the rate (0.1 instead of 0.2 of full range per step, per sign of a[7]); arms, robot1's gripper and actuator strength are unchanged, and the policy's timed close-then-lift sequence outruns robot0's slower fingers.

Across all 20 target episodes the half-rate model fits robot0's fingers to 0.034 mm RMSE (max 0.06 mm), while robot1 fits the unchanged 0.2 rate to 0.044 mm; arm joint response per commanded step is identical (0.128 in both environments for both robots). So the only detected change is the speed of robot0's gripper. Now I need to see how this produces failures. I will reconstruct the set-point c0 (and c1) for each target episode and its matched training episode, and print a compact timeline around the grasp and lift: a[7] sign, c0, finger gap, grasp flags, pot height, eef height. If the lift starts when c0 has not yet reached the closed value in target (but had in training), the hypothesis is confirmed; otherwise I look for loss of grasp later in the episode.

```python
PH = list(tg['phase_names'])
ph_tr, ph_tg = tr['phases'], tg['phases']
def cseq(A, col, speed): return np.array([recon_c(A[e,:,col], speed) for e in range(A.shape[0])])
c0_tr = cseq(act_tr,7,0.2); c1_tr=cseq(act_tr,15,0.2)
c0_tg = cseq(act_tg,7,0.1); c1_tg=cseq(act_tg,15,0.2)
def timeline(e_tg, t0, t1, step=2):
    s=seeds[e_tg]
    print('seed',s,'target success',tg['success'][e_tg],'train success',tr['success'][s])
    print(' t | TR: a7  c0  gap0  g0 g1 potz eefz0 | TG: a7  c0  gap0 g0 g1 potz eefz0 c1')
    for t in range(t0,t1,step):
        def row(O,A,P,c0,e):
            gap=O[e,t+1 if t+1<500 else t,65]-O[e,t+1 if t+1<500 else t,66]
            return f"{A[e,t,7]:+.2f} {c0[e,t]:+.1f} {gap*1000:5.1f} {int(P[e,t,2])} {int(P[e,t,3])} {O[e,min(t+1,499),2]:.3f} {O[e,min(t+1,499),56]:.3f}"
        print(f"{t:3d} | {row(obs_tr,act_tr,ph_tr,c0_tr,s)} | {row(obs_tg,act_tg,ph_tg,c0_tg,e_tg)} {c1_tg[e_tg,t]:+.1f}")
timeline(18, 20, 120, 2)
```