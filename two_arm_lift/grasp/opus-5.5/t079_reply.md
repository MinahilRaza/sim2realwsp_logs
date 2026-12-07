HYPOTHESIS: In the target environment robot0's gripper opens and closes about 0.53x as fast as in training, while both arms keep the training timing of their lift (robot1's own gripper is normal). Robot0 therefore loses synchrony and is still closing when the lift begins, so the grasp slips or is off-centre.

The two-term anticipation is saved and backed up in /work/best_3.

Run 77 shows that the late drops in seeds 56, 79 and 68 are grasp-quality failures, not policy releases. For long stretches before the drop (steps 280-310), robot0 had already lost two-pad contact (grasp0 = 0) at gaps of 0.019-0.022 m. Its fingers then slip shut (gap 0.009-0.002) and the pot tilts to 20-75°. Robot1 lets go only afterwards (a15 negative). Robot0's own a7 stays mostly positive until the slip. Seed 11 also fails in training.

These drops follow from the weak, off-centre initial grasps that the late close produces, so they are part of what the anticipation addresses. No separate hold-phase edit is needed.

Next, the robustness checks on the saved edit:
- the predicted effect in the training environment (training gripper model);
- sensitivity to the target gripper's speed being ±20-30% different from my fit;
- a breakdown of the proxies by initial-state bins (pot yaw, x and y offset) over the 100 training initial states, to make sure no region of the task's initial states is harmed.

The fix is robust if it beats the original at every gripper speed tested and in every initial-state bin.

```python
def proxies(W, r, a, O=obs_tr):
    gs=sim_gripper(W,O,r,a)[0]; el=early_late(gs,O,tm_tr,ezmin_tr); cl=gap_at(gs,ls_tr)
    return el, cl
print('gripper-speed sensitivity (train trajectories, model ramp rate r):')
for lab,r_,a_ in [('TRAIN gripper r=.211',0.211,0.318),('target r x1.3 (.144)',0.144,0.263),('target r x1.15',0.128,0.263),('target r=.111',0.111,0.263),('target r x0.85',0.094,0.263),('target r x0.7',0.078,0.263)]:
    s=[]
    for nm,W in [('orig',W_orig),('edit',Wc),('F1g.55',Wbest)]:
        el,cl=proxies(W,r_,a_); s.append(f'{nm}: late {el[1]:.2f} early {el[0]:.2f} good {el[2]:.2f} closed@lift {np.nanmean(cl<0.03):.2f}')
    print(f'  {lab:22s} | '+' | '.join(s))
# initial-state bins (train trajectories, target gripper)
yaw0=yaw_of(obs_tr[:,0,3:7]); yaw_rel=((yaw0-np.median(yaw0)+180)%360)-180
px=obs_tr[:,0,0]; py=obs_tr[:,0,1]
gso=sim_gripper(W_orig,obs_tr,0.111,0.263)[0]; gse=sim_gripper(Wc,obs_tr,0.111,0.263)[0]
def per_ep_class(gs):
    tc=first_below(gs,0.025,5); cls=np.full(100,'none',dtype=object)
    for e in range(100):
        if tc[e]<0 or tm_tr[e]<0: continue
        h=obs_tr[e,tc[e],56]-ezmin_tr[e]; dt=tc[e]-tm_tr[e]
        cls[e]='early' if (dt<0 and h>0.005) else ('late' if (dt>0 and h>0.005) else 'good')
    return cls
co=per_ep_class(gso); ce=per_ep_class(gse)
for nm,v,bins in [('yaw rel (deg)',yaw_rel,[-90,-30,-10,10,30,90]),('pot x',px,[-0.04,-0.01,0.01,0.04]),('pot y',py,[-0.04,-0.01,0.01,0.04])]:
    print(nm)
    for lo,hi in zip(bins[:-1],bins[1:]):
        m=(v>=lo)&(v<hi)
        if m.sum()==0: continue
        print(f'   [{lo:+.2f},{hi:+.2f}) n={m.sum():3d} orig good {np.mean(co[m]=="good"):.2f} late {np.mean(co[m]=="late"):.2f} | edit good {np.mean(ce[m]=="good"):.2f} late {np.mean(ce[m]=="late"):.2f} early {np.mean(ce[m]=="early"):.2f} | train succ {tr["success"][m].mean():.2f}')
```