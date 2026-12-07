HYPOTHESIS: E1 is nearly neutral. Alone it moves the commanded z by only −0.03 to −0.19 mm/step and the commanded y by +0.3 to +0.9 mm/step, with realised y about 3% of that. Almost all of the hold repair comes from E2, which adds +4.5 mm/step in x and +4.8 in z in hold.

E1's small downward push near the close, together with its small a_grip reduction there, points the right way for stalls with the larger cube. I keep it as a faithful calibration of the cube-size difference, not as a major fix.

One more timing check on E2. The gate fires about 5 steps after the first sustained close command. The added +4.7 mm/step must not start lifting before the fingers have clamped, otherwise it could pull the hand away from a cube that is not yet gripped. I will compare, around the close and in the target, three things: the original policy's own commanded z, E2's add, and the finger width and its closing rate. E2 is safe if its add only becomes large after the fingers have settled near the held width, and if it stays smaller than what the policy already commands for lifting at the same time.

```python
rels=[-5,0,2,4,6,8,10,15,20,30]
for nm,O,A,fc,Jm in (('train',Otr,Atr,fc_tr,Jtr),('target',Otg,Atg,fc_tg,Jtg)):
    Ao=acts(Wo,O); dC2=dcart(W_E2,O,Jm)
    Cz_o=0.05*np.einsum('etj,etj->et',Jm[...,2,:],Ao[...,:7])*1000
    fw=(O[...,56]-O[...,57]); gate=h1_125(Wc,O)
    print(nm)
    rows=[]
    for rel in rels:
        idx=[(e,fc[e]+rel) for e in range(O.shape[0]) if 0<=fc[e]+rel<500]
        ee=np.array([i[0] for i in idx]); tt=np.array([i[1] for i in idx])
        held=np.median(fw[ee,np.minimum(tt+40,499)])
        rows.append(dict(rel=rel, policy_Cz_mm=Cz_o[ee,tt].mean(), E2_add_Cz_mm=dC2[ee,tt,2].mean(), frac_gate_gt0=(gate[ee,tt]>0).mean(),
                         finger_w=fw[ee,tt].mean(), width_vs_final=(fw[ee,tt]-fw[ee,np.minimum(tt+40,499)]).mean(), cube_dz_mm=1000*(O[ee,tt,2]-O[ee,fc[ee],2]).mean()))
    print(pd.DataFrame(rows).round(3).to_string(index=False))
```