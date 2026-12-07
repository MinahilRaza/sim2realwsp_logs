HYPOTHESIS: the target pot is larger (handles 2.8 cm higher, 1.4 cm farther out). The policy's descent is a saturated, configuration-phased drive (mainly shoulder joint 1 clipped at +1) that ignores handle height. The open gripper therefore reaches the raised bar/rim about 10 steps early and about 5 cm inboard and lands on it.

Neither lever works. An output up-bias of up to 20 mm barely changes the target crossing (step 15 → 14, radial -5.2 → -4.9 / -3.5 cm). The proprioceptive recalibration in either direction changes it by less than 0.5 cm. The most likely reason for the bias failing is clipping: joint 1 sits at pre-clip +2.7, so its share of the bias is swallowed, while the bias on the unsaturated joints shifts the path in other directions. I'll quantify each joint's contribution to the commanded vertical and radial displacement during the target approach (steps 0-15, surrogate, original weights), with clipped actions. That shows which joints actually carry the descent and the outward motion, and whether the descent is fixed by joint-1 saturation. That determines which output rows (and by how much) a vertical edit must act on.

```python
res_,Osim_tg,Asim_tg=crossing_stats(Wt,init_tg,T=20)
for r in (0,1):
    qs=slice(19,26) if r==0 else slice(69,76); rows=slice(0,7) if r==0 else slice(8,15); P=P0 if r==0 else P1
    cz=[];cr=[]
    for t in range(0,16,3):
        O_=Osim_tg[t]; A_=Asim_tg[t][:,rows]; ax=handle_axis(O_,r)
        Js=np.array([jac(q,P)[:3] for q in O_[:,qs]])  # [N,3,7]
        contrib=Js*0.05*A_[:,None,:]   # [N,3,7]
        cz.append(contrib[:,2,:].mean(0)*1000)
        cr.append((np.einsum('nij,ni->nj',contrib[:,0:2,:],ax)).mean(0)*1000)  # outward (toward handle side, away from pot)
    print('robot',r,'per-joint contribution to cmd z (mm), rows=t 0,3,..15:\n',np.array(cz).round(1))
    print('   per-joint contribution to outward cmd (mm):\n',np.array(cr).round(1))
    print('   mean clipped action t0-15:', Asim_tg[:16,:,rows].mean((0,1)).round(2))
```