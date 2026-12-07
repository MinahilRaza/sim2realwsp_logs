HYPOTHESIS: The target cube is larger and much heavier, and the carry sag (~0.9 cm) has two parts. About half comes from the extra weight: load 0.069 against a local height-feedback gain of ≈0.15 per cm. The other half is an input-reading effect: the bigger cube leaves the fingers ~3.5-7 mm wider per finger, and the policy reads that as a cue to lift less.

With a physically consistent raise (joints, eef and cube moved together), the policy's lift drive falls by ≈0.15 per cm, so E1's +0.066 raises the carry equilibrium by only ≈0.44 cm. That is about half of the observed 0.87 cm (eef) / 1.15 cm (cube) sag. At equal height, target carry states produce ~0.07 less lift than training states. The earlier counterfactual (closing the finger reading by 3.5 mm raises lift by +0.017) shows the wider finger reading is part of this. Next I will check whether an input-side recalibration of the finger reading is safe. On approach, near-cube and carry states of both environments I will shift the gripper_qpos reading toward closed by 2, 3.5 and 5 mm per finger. That is ≈ the cube half-size increase (target 2.40-2.50 vs 2.00-2.20 cm, mean shift 3.6 mm). I will measure the change in arm actions, lift drive and gripper command per phase. If approach actions and the close timing barely change while carry lift rises, a finger-reading recalibration (b0 shift along W0's gripper_qpos columns) is a viable second, cause-level fix.

```python
dh_mean=(half_tg.mean()-half_tr.mean()); print('mean half-size increase %.4f m'%dh_mean)
def shift_fingers(O,dl):
    X=O.copy(); X[:,56]-=dl; X[:,57]+=dl; return X
rows=[]
for lab,D,nE,P in [('train',tr,100,Pft),('target',tg,20,Pfg)]:
    O=D['obs'][:nE].reshape(-1,60); p=P.reshape(-1)
    for k,nm in names.items():
        mm=p==k; base=policy_act(W0o,O[mm])
        for dl in [0.002,0.0035,0.005]:
            a1=policy_act(W0o,shift_fingers(O[mm],dl)); da_=a1-base
            rows.append(dict(env=lab,phase=nm,shift=dl,mean_abs_arm=np.abs(da_[:,:7]).mean(),dlift=(da_[:,:7]@Jz).mean(),dgrip=da_[:,7].mean(),
                             grip_signflip=(np.sign(a1[:,7])!=np.sign(base[:,7])).mean()))
print(pd.DataFrame(rows).round(4).to_string())
```