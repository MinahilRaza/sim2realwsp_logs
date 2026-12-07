HYPOTHESIS: the weak target gripper cannot shove the handle shaft aside, so the door-side finger blocks whenever the fingers open with the shaft offset ≳ +0.7 cm toward it along the finger axis—which is the policy's habitual alignment (+0.6 ± 0.45 cm)—so ~30% of target grasps block and ~10% never recover; shifting the policy's perceived hand position ~5 mm toward the door (so it aligns ~5 mm farther away) should remove most blocks

My previous "offset at opening" measure was taken after release for the blocked episodes, so it did not discriminate; the correct quantity is the finger-axis offset when the fingers START to open (finger 2, the free finger, begins moving). I will recompute it for all target and training episodes and check that it separates blocked from unblocked target episodes (threshold ≈ +0.007), and that training failures sit at large offsets; then I will size the shift. I will also check how the world-frame inputs (hy, eef_y, door_to_eef_y) map onto the finger-axis offset at that moment, which determines the input-shift implementation.

```python
def yg_at_open_start(o):
    q1=o[:,61]; t_o=np.argmax((q1<-0.004)&(np.arange(500)>25))
    vals=[]; 
    for t in range(t_o,min(t_o+6,500)):
        R=quat_to_R(o[t,52:56]); vals.append((R.T@o[t,10:13])[1])
    R=quat_to_R(o[t_o,52:56])
    return t_o, np.mean(vals), o[t_o,11], R[:,1]
res_tg=[yg_at_open_start(tg['obs'][e]) for e in range(20)]; res_tr=[yg_at_open_start(tr['obs'][e]) for e in range(100)]
print('TARGET: ep, t_open_start, yg(mean 6 steps), hy, blocked, succ')
for e in range(20):
    t_o,yg,hy,ax=res_tg[e]; print(f'{e:2d} {t_o:3d} yg={yg:+.4f} hy={hy:+.4f} {"BLOCKED" if blocked_tg[e] else "-":8s} succ={int(tg["success"][e])}')
yg_tr=np.array([r[1] for r in res_tr]); hy_tr=np.array([r[2] for r in res_tr]); axes=np.array([r[3] for r in res_tr])
print('TRAIN yg at open start: mean %.4f std %.4f min %.4f max %.4f ; failures: %s'%(yg_tr.mean(),yg_tr.std(),yg_tr.min(),yg_tr.max(),np.round(yg_tr[fails_tr],4)))
blocked_tr=np.array([asym_tr[e].min()<-0.008 for e in range(100)]); print('train blocked eps yg:', np.round(yg_tr[blocked_tr],4))
print('train: fraction yg>0.007: %.2f'%(yg_tr>0.007).mean(), ' hy mean %.4f'%hy_tr.mean(), ' corr(yg,hy) %.2f'%np.corrcoef(yg_tr,hy_tr)[0,1])
print('gripper y-axis (finger axis) in world at open start: mean', np.round(axes.mean(0),3), 'std', np.round(axes.std(0),3))
# linear fit yg ~ a*hy + b*hx + c (to see how world offsets map)
X=np.stack([np.array([tr['obs'][e][res_tr[e][0],10] for e in range(100)]), hy_tr, np.ones(100)],1)
coef=np.linalg.lstsq(X,yg_tr,rcond=None)[0]; print('yg ≈ %.2f*hx + %.2f*hy + %.4f'%tuple(coef))
```