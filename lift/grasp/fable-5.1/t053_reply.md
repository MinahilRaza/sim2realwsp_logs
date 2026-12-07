HYPOTHESIS: The target's rigid contacts expose the under-gained learned reach (contact errors ~1 cm that wedge or spin yawed cubes) and put the hold into finger states (separation ≈ cube width, no sinking) the network only saw transiently in training.

The anticipatory shift turned out to be weak and not free: shifting the perceived cube by −4.5 mm in x moves the closing decision only ~1 step earlier (88.2→87.1) and the predicted contact offset by ~1.3 mm, while flipping the gripper sign in 1.4–1.5% of training/hold steps, so I reject it (the closing decision is not a sharp function of the x offset). Before deciding whether anything beyond Edits A+B is worth the risk, I will check the hold phase itself in the target, because two successful target episodes end with the cube only 3–4 mm above the success height (ep1 0.843, ep2 0.844 vs ≈0.864 in training): I will compare, in the hold phase (t>150), the cube height relative to the eef, its drift over time (slow slipping in the grip), the eef height, and the gripper sign statistics between matched training and target episodes. If the cube sags in the grip or the eef holds lower in the target, unseen episodes could fail the z>0.84 test while still holding the cube, which would point to a different kind of edit (lift height); if the heights are stable, A+B remains the candidate and I will spend the remaining effort on verifying their recovery behaviour.

```python
print("hold phase t>=150: per-episode final cube z, eef z, cube-eef dz, a7 frac>0, lateral drift speed, finger sep")
print(" ep | TRAIN: cz_end eefz_end  dz_end  dz_150  a7>0  drift(mm/step) sep || TARGET: cz_end eefz_end dz_end dz_150 a7>0 drift sep")
for e in range(20):
    out=[]
    for obs,acts in [(otr,atr),(otg,atg)]:
        o=obs[e]; a=acts[e]; h=np.arange(150,500)
        drift=np.linalg.norm(np.diff(o[150:,45:47],axis=0),axis=1).mean()*1000
        out+= [o[-1,2],o[-1,47],o[-1,2]-o[-1,47],o[150,2]-o[150,47],(a[h,7]>0).mean(),drift,(o[-1,56]-o[-1,57])]
    print("%2d | %.3f %.3f %+.4f %+.4f %.2f %.2f %.3f || %.3f %.3f %+.4f %+.4f %.2f %.2f %.3f"%(e,*out))
# population stats
trz=otr[:,-1,2]; tgz=otg[:,-1,2]
print("train final cube z: mean %.4f min(succ) %.4f ; frac in (0.84,0.85): %.2f"%(trz.mean(),trz[trz>0.84].min(),((trz>0.84)&(trz<0.85)).mean()))
print("target final cube z (succ): ",np.round(np.sort(tgz[tgz>0.84]),3))
print("train eef z at end mean %.4f std %.4f; target %.4f std %.4f"%(otr[:,-1,47].mean(),otr[:,-1,47].std(),otg[:,-1,47].mean(),otg[:,-1,47].std()))
# cube z relative to eef over time in target successes vs train (sag)
for e in [1,2,4,9]:
    o=otg[e]; print("tg ep%d cube-eef dz at t=120,200,300,400,499:"%e, np.round([o[t,2]-o[t,47] for t in [120,200,300,400,499]],4), " eef z:",np.round([o[t,47] for t in [120,200,300,400,499]],3))
```