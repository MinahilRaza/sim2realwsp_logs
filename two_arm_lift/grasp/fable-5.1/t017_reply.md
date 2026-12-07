HYPOTHESIS: The network's lift trigger is a "robot0 fingers have stopped" detector (finger-velocity reading) combined with arm-progress cues; in the target the half-speed fingers (−0.03 m/s) read as nearly stopped, so the lift starts ~5 steps before the fingers touch the handle; rescaling the network's reading of robot0's finger velocity (k≈2-3) recalibrates the detector so the lift waits for actual contact.

The 2-D scan shows velocity dominates the trigger (lift output 1.5 → −0.1 as v goes 0 → −0.10 m/s, position shifts it only ~0.7), and the lag-compensation term adds little, so I drop τ and use pure velocity scaling. k = 3 brings the target's pre-contact lift output (0.51, joint-1 action +0.37, 11% lifting steps) below the training reference (0.91, +0.14, 29%), k = 2 gets about halfway. The risk of larger k is side effects in other phases (fast opening at the start, hold-phase noise). I now quantify per-phase action changes (approach / closing / hold) for k = 2, 2.5, 3 on both datasets, per action component, to pick the smallest k that fixes the trigger without disturbing the approach or hold.

```python
def phase_masks(obs, acts, T):
    E=obs.shape[0]; M=np.zeros((E,500),dtype=int)  # 0 approach,1 closing,2 hold/after
    for e in range(E):
        c=int(T.close0[e]); f=contact_step(obs,e,T)
        if c<0: M[e,:]=0; continue
        M[e,c:]=1
        if f>0: M[e,f+2:]=2
    return M
M_tr=phase_masks(tr['obs'],tr['actions'],T_tr); M_tg=phase_masks(tg['obs'],tg['actions'],T_tg)
A0tr=act(W,tr['obs'].reshape(-1,119)).reshape(100,500,16); A0tg=act(W,tg['obs'].reshape(-1,119)).reshape(20,500,16)
names=['r0j0','r0j1','r0j2','r0j3','r0j4','r0j5','r0j6','r0grip','r1j0','r1j1','r1j2','r1j3','r1j4','r1j5','r1j6','r1grip']
for k in [2.0,2.5,3.0]:
    Wk=edit_qvel(k)
    Aktr=act(Wk,tr['obs'].reshape(-1,119)).reshape(100,500,16); Aktg=act(Wk,tg['obs'].reshape(-1,119)).reshape(20,500,16)
    print(f'--- k={k}')
    for nm,A0,Ak,M in [('train',A0tr,Aktr,M_tr),('target',A0tg,Aktg,M_tg)]:
        d=Ak-A0
        for p,pn in enumerate(['approach','closing','hold']):
            sel=M==p
            print(f'{nm:7s} {pn:9s} n={sel.sum():6d} mean|da| {np.abs(d[sel]).mean():.3f}  frac|da|>0.3 {(np.abs(d[sel]).max(-1)>0.3).mean():.3f}  per-comp mean da:', np.round(d[sel].mean(0),2))
    # gripper sign flips (relevant for ratchet)
    for nm,A0,Ak,M in [('train',A0tr,Aktr,M_tr),('target',A0tg,Aktg,M_tg)]:
        flips0=(np.sign(Ak[...,7])!=np.sign(A0[...,7])); flips1=(np.sign(Ak[...,15])!=np.sign(A0[...,15]))
        print(f'{nm}: robot0 grip sign flips frac {flips0.mean():.4f} (approach {flips0[M==0].mean():.4f}, closing {flips0[M==1].mean():.4f}, hold {flips0[M==2].mean():.4f}); robot1 {flips1.mean():.4f}')
```