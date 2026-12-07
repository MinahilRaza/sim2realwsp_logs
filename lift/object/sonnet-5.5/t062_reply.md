HYPOTHESIS: E2's timing is safe. At the close, the policy's own commanded Cz is −8.9 mm/step (target), the add is +0.3, and the gate fires on only 5% of episodes. The add reaches +3 mm/step only at rel +4, once the policy's own command has turned upward (−3.5 → +13 mm/step by rel +6), so E2 never pulls the hand away from an unclamped cube.

A secondary observation is that target lifts are slower (cube Δz at rel +30 is 22.7 mm against 41.7 in train) and the holds are often wide (fw 0.056–0.07, with diagonal grasps). That is consistent with a heavier cube slipping and rotating inside the pads, and E2 also helps the slow lift.

Now I state and run the offline check I will rely on for the predicted effect. For each target episode, take the mean E1+E2 commanded-z add over its last 100 steps (original minus edited at the recorded states). Divide by the empirical equilibrium slope k = 0.52 mm/step per mm, with a range of 0.35–0.8, to predict the new hold height shift. Then add this to the recorded cube z and count the episodes whose predicted final z exceeds 0.84, with the fraction of last-100 steps above 0.84. The prediction passes if episodes 10 and 15 move from 0.837 to above 0.845 for all k in the range, and no currently successful episode drops.

```python
Ae_tg=acts(Wc,Otg); Ao_tg=acts(Wo,Otg)
dCz=0.05*np.einsum('etj,etj->et',Jtg[...,2,:],(Ae_tg-Ao_tg)[...,:7])*1000     # mm/step commanded
rows=[]
for e in range(20):
    z=Otg[e,-100:,2]; add=dCz[e,-100:].mean()
    r=dict(ep=e, succ_now=int(tg['success'][e]), z_last=Otg[e,-1,2], z_med100=np.median(z), mean_add_mm=add, frac_above_now=(z>0.84).mean())
    for k in (0.35,0.52,0.8):
        sh=add/k/1000
        r[f'zfin_k{k}']=Otg[e,-1,2]+sh; r[f'frac_above_k{k}']=((z+sh)>0.84).mean()
    rows.append(r)
P=pd.DataFrame(rows)
pd.set_option('display.width',250)
print(P.round(4).to_string(index=False))
for k in (0.35,0.52,0.8):
    ok=(P[f'zfin_k{k}']>0.84)
    # episodes that are not stalls: exclude ep 2 (stall) from "hold-capable"
    print(f'k={k}: predicted last-step z>0.84 in {ok.sum()}/20 ; among non-stall episodes {ok[P.ep!=2].sum()}/19 ; mean frac steps above (non-stall) {P[f"frac_above_k{k}"][P.ep!=2].mean():.3f} vs now {P.frac_above_now[P.ep!=2].mean():.3f}')
```