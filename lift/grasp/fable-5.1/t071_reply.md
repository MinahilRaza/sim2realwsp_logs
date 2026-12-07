HYPOTHESIS: The target's rigid contacts break the sloppy learned grasps (pop-outs, wedges, deadlocks, slow slip); for side-lying cubes the policy's lateral approach may or may not exist — my "toward-cube" metric was mis-scaled by 1000, so the previous conclusion about the missing approach is unreliable.

The report function divided the projected lateral command by 1000 after it was already in mm/step, so "+0.001" means ≈+1 mm/step toward the cube — the same value appears in normal approach states where the arm clearly moves toward the cube — and the earlier claim that the policy "does not approach side-lying cubes" is unsupported. I now recompute the lateral command toward the cube correctly (mm/step, with the lateral-offset direction) for the deadlock states under original and current weights, for the open-finger case tr84, and for reference approach states, and also report the raw predicted Δx,Δy to make sure the metric is sound. If the edited policy moves toward the cube at ~1 mm/step while rising/opening in the deadlock states, the partial unfreezing is more useful than I concluded; if the original already did so (and the arm nonetheless stayed static in the data), the linear eef model is unreliable in those configurations and I should weight it less.

```python
def toward_cmd(Wx,o):
    a=policy_act(Wx,o); dl=deef(a); g=o[:,7:9]; n=np.maximum(np.linalg.norm(g,axis=1),1e-6)
    return ((dl[:,0]*g[:,0]+dl[:,1]*g[:,1])/n), dl, a
for nm,o in [("tr57",otr[57,300:500]),("tr22",otr[22,400:500]),("tr89",otr[89,400:500]),("tr84",otr[84,150:500]),("tr86",otr[86,150:500]),("tg15",otg[15,300:500]),("approach ref",S),("tg0 recovery 160-185",otg[0,160:185])]:
    for lbl,Wx in [("orig",Worig),("edit",W)]:
        tw,dl,a=toward_cmd(Wx,o)
        print("%-22s %-5s toward %+.2f mm/step | pred dxy %s | actual eef dxy/step %s mm | g2c xy %s cm | dz %+.2f a7 %+.2f"%(nm,lbl,tw.mean(),np.round(dl[:,:2].mean(0),2),np.round(np.diff(o[:,45:47],axis=0).mean(0)*1000,2) if len(o)>1 else "",np.round(o[:,7:9].mean(0)*100,1),dl[:,2].mean(),a[:,7].mean()))
```