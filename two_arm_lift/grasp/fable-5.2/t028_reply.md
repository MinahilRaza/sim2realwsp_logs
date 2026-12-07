HYPOTHESIS: The policy uses robot0's finger velocity as its "still closing, do not lift" signal; in the target environment robot0's gripper slews at half rate, so the signal is half as strong, robot0's arm lifts before the fingers have clamped handle0, giving a missed or misplaced grip that later slips or forces a slow re-grasp.

The hand-velocity model (R² 0.93 in free approach) says the hand responds slowly: vertical velocity follows v_next = 0.90·v + 0.0157·command, steady gain 0.16. A constant +10 mm/step command held for the 9 extra closing steps therefore lifts the hand about 5-6 mm, and the unedited target-level +25 about 14 mm (before the self-reinforcement by arm velocity), consistent with the centimetre-scale misses seen. Under ×2 the 15% residual states (+5 to +15) would rise 3-8 mm, borderline for a few percent of episodes, while ×3 would remove that but read finger speeds beyond the trained range. To weigh this, I need to know what else the finger-velocity reading drives. I will fit horizontal Jacobian rows too and compare, on the frozen arrival states, the full commanded hand motion (x, y, z) of both robots and the gripper outputs for: training-rate fingers unedited (the reference), target-rate ×2, and target-rate ×3. If ×3 distorts the other components far from the reference, the calibrated ×2 is the safer choice.

```python
def fit_J(O, js, pidx, tlo=30, thi=120):
    dq = (O[:,tlo+1:thi+1,js]-O[:,tlo:thi,js]).reshape(-1,7)
    J=[];r2s=[]
    for k in range(3):
        d = (O[:,tlo+1:thi+1,pidx+k]-O[:,tlo:thi,pidx+k]).reshape(-1)
        j,_,_,_=lstsq(dq,d,rcond=None); J.append(j); r2s.append(1-((d-dq@j)**2).sum()/((d-d.mean())**2).sum())
    return np.array(J),r2s
J0,r0=fit_J(obs_tr,fields['robot0_joint_pos'],54); J1,r1=fit_J(obs_tr,fields['robot1_joint_pos'],104)
print('R2 xyz robot0',np.round(r0,3),'robot1',np.round(r1,3))
def cart_cmd(out):
    a=np.clip(out,-1,1); return 50*(a[...,0:7]@J0.T), 50*(a[...,8:15]@J1.T)   # mm per step commanded
def frozen_cart(O_all, full0_all, variants_rates):
    acc={k:[] for k in variants_rates}
    for e in range(O_all.shape[0]):
        f0=full0_all[e]
        if f0<=0 or f0>150: continue
        lo=max(f0-12,0); tb=lo+int(np.argmin(O_all[e,lo:f0+3,56]))
        for k,(Wd,speed) in variants_rates.items():
            O,c,p,v = synth_seq(O_all[e,tb], speed, nsteps=28, c_start=-1.0, p_start=0.039)
            sl = slice(4,8) if speed==0.2 else slice(6,14)
            out=raw_out(Wd,O[sl]); c0_,c1_=cart_cmd(out)
            acc[k].append(np.concatenate([c0_.mean(0),c1_.mean(0),[out[:,7].mean(),out[:,15].mean()]]))
    return {k:np.array(v) for k,v in acc.items()}
VR={'ref: orig @train-rate':(W,0.2),'orig @target-rate':(W,0.1),'A2 @target-rate':(make_A(2.0),0.1),'A3 @target-rate':(make_A(3.0),0.1),'A4 @target-rate':(make_A(4.0),0.1)}
fc=frozen_cart(obs_tr,full0_tr,VR)
ref=fc['ref: orig @train-rate']
print('columns: r0 dx dy dz | r1 dx dy dz (mm/step cmd) | a7 a15 (raw)')
for k,v in fc.items():
    print(f"{k:24s} mean {np.round(v.mean(0),1)}  | mean abs dev from ref {np.round(np.abs(v-ref).mean(0),1)}")
```