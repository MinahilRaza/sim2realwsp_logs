HYPOTHESIS: The target gripper ramps about 3x slower in both directions. In the original policy the slowly closing fingers read as nearly stopped, so the arm starts its lift before the fingers have closed on the carton. Once the lift starts, it sustains itself through joint velocity and acceleration, so the grasp is missed (seed 9: fingers close to 6 mm on nothing).

Run 50 shows two limits of Fix A. In seed 9, after the lift has already started (t≥72), Fix A no longer reverses it (dz still +15 to +19 mm/step). Fix A therefore depends on acting at the decisive step, before lift momentum builds; per my notes it does there in 15 of 18 episodes. In seed 3, Fix A raises the intended descent during closing from about -25/-39 to -40/-56 mm/step, while the hand barely moves. A finger is probably pressing on the carton top, and the carton later tips.

This raises the question of how strongly the policy should push while closing. Under Fix A the per-step push may match training, but it lasts 3x longer. I will compare intended dz per state across three cases at matched finger-closing states: training, target-original and target-Fix-A, binned by perceived closing speed. If target-A per-step dz matches training, Fix A recovers training-like per-step behaviour, and the extra total push comes only from duration. That would justify limiting the closing-phase descent by duration, roughly 1/3. If target-A pushes harder per step than training, k=3.05 over-drives the pathway.

```python
def closing_mask(O, vthr, wmin=0.045):
    w=O[...,60]-O[...,61]; v=O[...,62]-O[...,63]
    return (v<vthr)&(w>wmin)
def dz_all(O, W):
    ob=O.reshape(-1,64); a=acts(W,ob); Jb=jac_batch(ob[:,14:21].astype(np.float64))
    return (np.einsum('nij,nj->ni',Jb,0.05*np.clip(a[:,:7],-1,1))[:,2]*1000).reshape(O.shape[:2])
dzTR=dz_all(tr['obs'],Wo); dzTG0=dz_all(tg['obs'],Wo); dzTGA=dz_all(tg['obs'],Wc)
mtr=closing_mask(tr['obs'],-0.03); mtg=closing_mask(tg['obs'],-0.01)
print('train closing states n',mtr.sum(),'dz mean/median',dzTR[mtr].mean().round(1),np.median(dzTR[mtr]).round(1),'frac dz>0',np.mean(dzTR[mtr]>0).round(2))
print('target closing states n',mtg.sum())
print('  orig dz mean/median',dzTG0[mtg].mean().round(1),np.median(dzTG0[mtg]).round(1),'frac>0',np.mean(dzTG0[mtg]>0).round(2))
print('  FixA dz mean/median',dzTGA[mtg].mean().round(1),np.median(dzTGA[mtg]).round(1),'frac>0',np.mean(dzTGA[mtg]>0).round(2))
# restrict to closing states where arm not yet lifting (eef vz recorded <=0.5 mm/step) -> 'pre-lift'
vz_tr=np.zeros(tr['obs'].shape[:2]); vz_tr[:,1:]=np.diff(tr['obs'][:,:,51],axis=1)*1000
vz_tg=np.zeros(tg['obs'].shape[:2]); vz_tg[:,1:]=np.diff(tg['obs'][:,:,51],axis=1)*1000
m1=mtr&(vz_tr<=0.5); m2=mtg&(vz_tg<=0.5)
print('pre-lift: train n',m1.sum(),'dz med',np.median(dzTR[m1]).round(1),'frac>0',np.mean(dzTR[m1]>0).round(2),
      '| tg orig med',np.median(dzTG0[m2]).round(1),'frac>0',np.mean(dzTG0[m2]>0).round(2),'| tg A med',np.median(dzTGA[m2]).round(1),'frac>0',np.mean(dzTGA[m2]>0).round(2), 'n',m2.sum())
m3=mtg&(vz_tg>0.5)
print('already lifting target closing states n',m3.sum(),'orig frac>0',np.mean(dzTG0[m3]>0).round(2),'A frac>0',np.mean(dzTGA[m3]>0).round(2))
# per-episode closing duration (steps fingers moving closed) train vs target
dur_tr=mtr.sum(1); dur_tg=mtg.sum(1)
print('closing steps per ep: train median',np.median(dur_tr[dur_tr>0]),' target median',np.median(dur_tg[dur_tg>0]))
```