HYPOTHESIS: The network's lift trigger is mainly a "robot0 fingers have stopped" detector on the finger-velocity input plus arm/time cues; the half-speed target gripper makes slowly closing fingers read as stopped, so robot0 stops descending and lifts before the fingers close on the handle; amplifying the perceived robot0 finger velocity by k=2.5 recalibrates the detector.

The edit is saved (W0 columns 67-68 ×2.5 with the exact b0 correction; copy in /work/best_1). In seed 53 the edited policy replaces the premature lift at steps 25-30 (joint-1 −0.08…−0.64 while 5 cm from the handle) with continued descent (+0.3…+0.6), as intended. One more robustness check concerns the hold phase: in training the fingers occasionally slip and re-close (qvel spikes of ±0.02-0.05 m/s); the edit amplifies those readings 2.5×, so I verify that at such hold-phase steps the edited actions stay close to the original ones (no gripper opening, no large arm motions), in both environments. I also record the per-episode summary of where the edited policy's actions differ most from the original in each target episode.

```python
Wk={n: load(n) for n in NAMES}
for nm,obs,M,T in [('train',tr['obs'],M_tr,T_tr),('target',tg['obs'],M_tg,T_tg)]:
    E=obs.shape[0]; A0=act(W,obs.reshape(-1,119)).reshape(E,500,16); Ak=act(Wk,obs.reshape(-1,119)).reshape(E,500,16)
    qv=fld(obs,'robot0_gripper_qvel')[...,0]
    sel=(M==2)&(np.abs(qv)>0.02)   # hold-phase finger slip events
    d=Ak-A0
    print(f'{nm}: hold-phase steps with |qvel0|>0.02: n={sel.sum()}, mean|da| {np.abs(d[sel]).mean():.3f}, max|da| {np.abs(d[sel]).max():.2f}, mean da per comp {np.round(d[sel].mean(0),2)}')
    print(f'   gripper0 sign flips at those steps: {(np.sign(Ak[sel][:,7])!=np.sign(A0[sel][:,7])).mean():.3f}; orig a0grip mean {A0[sel][:,7].mean():.2f} edited {Ak[sel][:,7].mean():.2f}; joint1 orig {A0[sel][:,1].mean():.2f} edited {Ak[sel][:,1].mean():.2f}')
    sel2=(M==2)&(np.abs(qv)<=0.02)
    print(f'   quiet hold steps: n={sel2.sum()}, mean|da| {np.abs(d[sel2]).mean():.4f}, frac any>0.3 {(np.abs(d[sel2]).max(-1)>0.3).mean():.4f}')
# per target episode: steps with largest change
A0=act(W,tg['obs'].reshape(-1,119)).reshape(20,500,16); Ak=act(Wk,tg['obs'].reshape(-1,119)).reshape(20,500,16); d=np.abs(Ak-A0).max(-1)
for j in range(20):
    big=np.where(d[j]>0.5)[0]
    print(f'seed {seeds_tg[j]:2d} succ={int(tg["success"][j])} close0={int(T_tg.close0[j]):3d} contact={contact_step(tg["obs"],j,T_tg):3d}: n steps |da|>0.5: {len(big):3d}; first 12: {big[:12]}')
```