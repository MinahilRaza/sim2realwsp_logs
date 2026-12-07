HYPOTHESIS: The target gripper's ramp is about 3x slower. In the original policy the slow closing reads as nearly stopped, weakening the descend-while-closing drive, and the arm-dynamics-driven lift latch then fires before the fingers reach the carton. Fix A, the finger-velocity recalibration, corrects the misreading. The remaining timing failures (latch, a7 blips, 20-step release dead time) are mismatches between the policy's own timing and the slower gripper.

Run 66 shows a latch-targeted alternative (Fix B) would be uneven. For unit 19, the one-sided closing detectors carry all of its closing inhibition (-1.49 of -1.37). For unit 58 they carry only -0.19, with mixed signs; its inhibition comes mostly from sign-symmetric units, which would also respond to opening. So B would have to cherry-pick inhibitory connections, which makes it a hand-crafted override. It could also make the hand press on the carton when the palm is blocked. A's per-state tests also understate it, because A's own descent drive should keep the arm from reaching the decelerated states where the latch fires.

Next I'll build the comparison table for candidates that differ in kind. These are A at k = 2, 3.05 and 4, and an output-side anticipation alternative C (a7 bias, close earlier vs release earlier). The metrics are: holds at premature-lift initiation states, per-step closing dz versus training, the share of carry and static-finger states unchanged, a7 sign flips by phase, and training-env side effects. I'll also verify that the saved edit equals make_qvel_scaled(3.05).

```python
W0A_,b0A_=make_qvel_scaled(3.05)
print('saved edit == k=3.05 recalibration:', np.allclose(load('W0'),W0A_), np.allclose(load('b0'),b0A_), 'edited files:', edited())
def phase_lab(P):
    lab=np.zeros(P.shape[:2],int)
    lab[P[...,1]]=1; lab[P[...,3]]=2; lab[P[...,4]]=3
    return lab
def metrics(Wset, name):
    out={'name':name}
    # M1 premature-lift initiation states (width>0.055)
    prem=[i for i,(s,t) in enumerate(init_list) if Oi[i,60]-Oi[i,61]>0.055]
    dzI=dz_of(Wset,Oi[prem]); out['M1 hold@premature-init']=f"{int((dzI<0).sum())}/{len(prem)}"
    # M2 closing pre-lift per-step dz (target) vs train orig
    m2=closing_mask(TGO,-0.01)&(vz_tg<=0.5)
    idx=np.argwhere(m2); ob=TGO[idx[:,0],idx[:,1]]; dz=dz_of(Wset,ob)
    out['M2 tg closing dz med']=round(float(np.median(dz)),1); out['M2 frac lift']=round(float(np.mean(dz>0)),3)
    # M3 static-finger states, both envs: mean |da|
    for nm,O,P in [('tg',TGO,TGP),('tr',TRO,TRP)]:
        ob=O.reshape(-1,64); a0=acts(Wo,ob); a1=acts(Wset,ob)
        v=np.abs(ob[:,62]-ob[:,63]); lab=phase_lab(P).ravel()
        st=v<0.005
        out[f'M3 {nm} static |da_arm|']=round(float(np.abs(a1[st,:7]-a0[st,:7]).mean()),4)
        out[f'M3 {nm} moving |da_arm|']=round(float(np.abs(a1[~st,:7]-a0[~st,:7]).mean()),3)
        for L,pn in [(0,'pre'),(2,'carry'),(3,'placed')]:
            m=lab==L
            out[f'{nm} a7 flips {pn}']=round(float((np.sign(a1[m,7])!=np.sign(a0[m,7])).mean()),3)
    return out
res=[metrics(Wo,'original')]
for k in [2.0,3.05,4.0]:
    res.append(metrics(Wk[k],f'A k={k}'))
for dlt in [+0.5,-0.5]:
    Wd=dict(Wo); Wd['b2']=Wo['b2'].copy(); Wd['b2'][7]+=dlt
    res.append(metrics(Wd,f'C a7 bias {dlt:+}'))
pd.set_option('display.width',250)
print(pd.DataFrame(res).set_index('name').T.to_string())
```