HYPOTHESIS: in the target the pull-phase grasp is looser (the handle ends off-centre, finger 1 at its limit), so the handle sometimes springs back and the door falls back after opening. That adds target-specific failures on top of the stall-at-reach failures that occur in both environments.

The free finger response is well described by the sign of a7 (R² 0.88 against 0.73 for linear a7), so the gripper integrates sign(a7). The sign coefficient is about 20% weaker in the target (−0.0013 against −0.0016). That could be real or a fitting artefact. Next I'll quantify "fall back" in all episodes: peak hinge minus final hinge, and the handle spring-back. I'll check how that depends on the pull-phase finger and eef-offset state, and compare train and target rates.

```python
def fall(O):
    g=O[:,:,hg]; h=O[:,:,hq]
    return g.max(1)-g[:,-1], 1.5708-np.abs(h[:,-1]), g.max(1), g[:,-1]
fb_tr,hb_tr,gm_tr,gl_tr=fall(O_tr); fb_tg,hb_tg,gm_tg,gl_tg=fall(O_tg)
print("train fall-back>0.01:", (fb_tr>0.01).sum(), "/100; handle sprung back>0.05:", (hb_tr>0.05).sum())
print("target fall-back>0.01:", (fb_tg>0.01).sum(), "/20; handle sprung back>0.05:", (hb_tg>0.05).sum())
print("train final hinge among opened-ever: mean", gl_tr[gm_tr>0.3].mean(), " target", gl_tg[gm_tg>0.3].mean())
print("fraction of eps ever >0.3: tr", (gm_tr>0.3).mean(), "tg", (gm_tg>0.3).mean())
print("train final hinge quantiles (opened)", np.round(np.quantile(gl_tr[gm_tr>0.3],[0.05,0.25,0.5,0.75]),3))
print("target final hinge quantiles (opened)", np.round(np.quantile(gl_tg[gm_tg>0.3],[0.05,0.25,0.5,0.75]),3))
# late-phase finger state & eef-handle y offset for opened eps
def late_state(O,idx):
    s=slice(400,500)
    return np.c_[O[idx,s,60].mean(1),O[idx,s,61].mean(1),O[idx,s,11].mean(1)]
ok_tr=np.where(gm_tr>0.3)[0]; ok_tg=np.where(gm_tg>0.3)[0]
Ltr=late_state(O_tr,ok_tr); Ltg=late_state(O_tg,ok_tg)
print("train late q1,q2,handle_to_eef_y mean/std:", Ltr.mean(0).round(4), Ltr.std(0).round(4))
print("target late:", Ltg.mean(0).round(4), Ltg.std(0).round(4))
print("train q1 quantiles", np.quantile(Ltr[:,0],[0,.1,.5,.9,1]).round(4))
# relation between late q1 and final hinge in train
print("corr(q1, last hinge) train:", np.corrcoef(Ltr[:,0], gl_tr[ok_tr])[0,1])
```