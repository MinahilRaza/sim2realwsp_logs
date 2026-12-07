HYPOTHESIS: In the target environment robot0's gripper opens and closes about 0.53x as fast as in training, while both arms keep the training timing of their lift (robot1's own gripper is normal). Robot0 therefore loses synchrony and is still closing when the lift begins, so the grasp slips or is off-centre.

Run 56 confirms that F1g v2 is saved and backed up in /work/best_1. It changes exactly W2[7,31], W2[7,202] and b2[7] (+0.261), so only robot0's gripper command is affected.

For the comparison of fundamentally different fixes, I will now evaluate F2 alone (W0 cols 67-68 × 1.9) and the combination F1g + F2, against F1g, phase by phase in both environments:
- the mean absolute change of robot0's and robot1's arm actions and of the gripper commands, per phase;
- the arms' vertical drive while robot0's fingers are still moving;
- the training-gripper early/late contact rates for F1g, as an honest estimate of its cost in the training environment.

F1g remains the preferred fix if F2 mostly perturbs the arms asymmetrically and in the hold phase, without changing the gripper timing.

```python
Wcombo={k:v.copy() for k,v in Wg2.items()}; Wcombo['W0'][:,67:69]*=1.9
alts={'F1g':Wg2,'F2 (vel x1.9)':Wf2,'F1g+F2':Wcombo}
for nm,o,ph,base in [('TRAIN',obs_tr,ph_tr,base_tr),('TARGET',obs_tg,ph_tg,base_tg)]:
    d0=d0of(o); g=gap(o); on=base['onset']; pre=np.arange(500)[None,:]<np.where(on>=0,on,500)[:,None]; cw=closing_window(o,ph,on)
    groups={'approach':pre,'closing window':cw,'grasp0&!lift':(~pre)&ph[...,2]&~ph[...,4]&~cw,'hold':ph[...,2]&ph[...,4],'no grasp0 post-onset':(~pre)&(~ph[...,2])&~cw}
    print(f'== {nm}: mean |delta action| (r0 arm, a7 sign-flip frac, r1 arm, a15 sign-flip frac)')
    a0=np.clip(base['pa'],-1,1)
    for anm,W in alts.items():
        pa=pre_out(W,o); a1=np.clip(pa,-1,1); s=[]
        for k,m in groups.items():
            s.append(f'{k}: {np.abs(a1[...,0:7]-a0[...,0:7])[m].mean():.3f} {np.mean(np.sign(pa[...,7][m])!=np.sign(base["pa"][...,7][m])):.2f} {np.abs(a1[...,8:15]-a0[...,8:15])[m].mean():.3f} {np.mean(np.sign(pa[...,15][m])!=np.sign(base["pa"][...,15][m])):.2f}')
        print(f'  {anm:14s} | '+' | '.join(s))
        v=o[...,67]-o[...,68]; mv=cw&(v<-0.03)&(g<0.05); dr=drive(pa)
        print(f'  {"":14s}   moving-finger states (n={mv.sum()}): r0z {dr[0][...,2][mv].mean():+.2f} r1z {dr[1][...,2][mv].mean():+.2f} mm/step')
el=early_late(sim_gripper(Wg2,obs_tr,0.211,0.318)[0],obs_tr,tm_tr,ezmin_tr); a=gap_at(sim_gripper(Wg2,obs_tr,0.211,0.318)[0],ls_tr)
print(f'F1g with TRAINING gripper on train trajectories: early {el[0]:.2f} late {el[1]:.2f} good {el[2]:.2f} median dt {el[3]} closed@lift {np.nanmean(a<0.03):.2f}  (orig: early 0.01 late 0.00 good 0.99)')
```