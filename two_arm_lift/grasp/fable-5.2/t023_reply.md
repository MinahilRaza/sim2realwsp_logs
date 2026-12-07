HYPOTHESIS: The policy uses robot0's finger velocity as its "still closing, do not lift" signal; in the target environment robot0's gripper slews at half rate, so the signal is half as strong, robot0's arm lifts before the fingers have clamped handle0, giving a missed or misplaced grip that later slips or forces a slow re-grasp.

Edit B (shift b2[7] so robot0 closes earlier) compares poorly: closing lasts a median 21 steps in target vs 9 in training, so about 12 steps of advance are needed; that requires a shift of about +1.0, the resulting advance varies from 5 to 26 steps across episodes (closing would begin a median 56 mm, up to 188 mm, from the handle), 8-13% of all gripper sign decisions flip, and re-opening after step 100 nearly disappears (4.8% → 0.2% of steps), i.e. the learned re-grasp behaviour is disabled. It also leaves the lift gate untouched (target hovering-and-closing states stay at -1.1 mm/step, 37% positive). So B is an open-loop timing patch with large side effects, whereas A restores the closed-loop gate. Next I quantify A's side effects on every recorded state in both environments: how much each of the 16 outputs changes, in which phase, and whether any gripper sign decisions flip, for s = 2 and 3.

```python
def phase_labels(O,P,c0,full0):
    E,T=O.shape[:2]; lab=np.empty((E,T),dtype=object)
    v=np.abs(O[...,67]); 
    for e in range(E):
        f=full0[e] if full0[e]>0 else T
        for t in range(T):
            if t<10: lab[e,t]='0-start(open)'
            elif v[e,t]>0.01: lab[e,t]='2-fingers moving'
            elif t<f: lab[e,t]='1-before first full close'
            else: lab[e,t]='3-after, fingers still'
    return lab
def side_effects(name,O,raw,P,c0,full0,variants):
    lab=phase_labels(O,P,c0,full0)
    for vn,Wd in variants.items():
        r2=raw_all(Wd,O); a1=np.clip(raw,-1,1); a2=np.clip(r2,-1,1); d=np.abs(a2-a1)
        print(f"== {name} {vn}: overall mean|da| arm0 {d[...,0:7].mean():.4f} grip0 {d[...,7].mean():.4f} arm1 {d[...,8:15].mean():.4f} grip1 {d[...,15].mean():.4f}; sign flips grip0 {(np.sign(raw[...,7])!=np.sign(r2[...,7])).mean():.4f} grip1 {(np.sign(raw[...,15])!=np.sign(r2[...,15])).mean():.4f}")
        for ph in sorted(set(lab.ravel())):
            m=(lab==ph)
            print(f"   {ph:28s} n={m.sum():6d} mean|da| arm0 {d[m][:,0:7].mean():.3f} grip0 {d[m][:,7].mean():.3f} arm1 {d[m][:,8:15].mean():.3f} grip1 {d[m][:,15].mean():.3f} | grip0 sign flips {(np.sign(raw[m][:,7])!=np.sign(r2[m][:,7])).mean():.3f} (to close {((raw[m][:,7]<0)&(r2[m][:,7]>0)).mean():.3f}, to open {((raw[m][:,7]>0)&(r2[m][:,7]<0)).mean():.3f})")
variants={'A2':make_A(2.0),'A3':make_A(3.0)}
side_effects('train',obs_tr,raw_tr,ph_tr,c0_tr,full0_tr,variants)
side_effects('target',obs_tg,raw_tg,ph_tg,c0_tg,full0_tg,variants)
```