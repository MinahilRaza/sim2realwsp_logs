HYPOTHESIS: Most training failures (7 of 9) are not hold failures but missed grasps. The hand ends up hovering about 4–5 cm above a cube that is still on the table, at ez ≈ 0.866, the same height as a normal lift. The target adds a hold-height deficit on top of that: the cube in successful hold sits at z = 0.8506 against 0.8644 in train, with 10% of steps below 0.845 against 1.4%.

So E2, the payload feed-forward, is the lever that matters most. Before leaning on it, I will re-verify its size with the accurate FK Jacobian instead of my earlier rough number. The equilibrium argument is that the hold commands must cancel the weight, so the mean commanded z in hold differs between the environments by Δw. The position-feedback slope k then gives the sag as Δw/k. I will compute Δw and k with FK-J from train versus target hold data. I will also compute what the currently saved edit commands in hold, to see the resulting equilibrium shift relative to train.

```python
def hold_mask(O,A,lo=200):
    m=np.zeros(A.shape[:2],bool); m[:,lo:]=True; return m&(A[...,7]>0)&(O[...,2]>0.84)
mtr=hold_mask(Otr,Atr); mtg=hold_mask(Otg,Atg)
print('hold steps train',mtr.sum(),'target',mtg.sum())
Cz_tr=Ctr[...,2][mtr]*1000; Cz_tg=Ctg[...,2][mtg]*1000
print('mean commanded z (mm/step) hold: train %.3f target %.3f  -> delta_w = %.3f'%(Cz_tr.mean(),Cz_tg.mean(),Cz_tg.mean()-Cz_tr.mean()))
ez_tr=Otr[...,47][mtr]; ez_tg=Otg[...,47][mtg]
print('mean eef z hold: train %.4f target %.4f diff %.2f mm'%(ez_tr.mean(),ez_tg.mean(),1000*(ez_tg.mean()-ez_tr.mean())))
# position feedback slope: commanded z vs eef z within-environment (hold), using pooled
for nm,ez,cz in (('train',ez_tr,Cz_tr),('target',ez_tg,Cz_tg)):
    sl=np.polyfit(ez*1000,cz,1)[0]; print(nm,'slope commanded z per mm eef z: %.3f'%sl)
# across-environment ratio: sag per unit delta_w
# Current edit: commanded z in hold, original weights vs edited weights
Wo={n:load_original(n) for n in NAMES}
for nm,O,A,m,Jm in (('train',Otr,Atr,mtr,Jtr),('target',Otg,Atg,mtg,Jtg)):
    Ao=acts(Wo,O); Ae=acts(Wc,O)
    cz_o=(0.05*np.einsum('etj,etj->et',Jm[...,2,:],Ao[...,:7]))[m]*1000
    cz_e=(0.05*np.einsum('etj,etj->et',Jm[...,2,:],Ae[...,:7]))[m]*1000
    print(nm,'hold commanded z (mm/step): original %.3f  edited %.3f  (edit adds %.3f)'%(cz_o.mean(),cz_e.mean(),(cz_e-cz_o).mean()))
```