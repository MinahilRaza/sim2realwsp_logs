HYPOTHESIS: the oscillation of the wrist and redundant joints (especially joint 2) is the cause of the premature gripper-closing trigger, so episodes where those velocities are more anomalous at the trigger should show a larger trigger-distance excess over their matched training episode.

The saved edit changes only rows 0, 2, 4, 5, 6 (mean |Δa| 0.06–0.2 per dim, exactly 0 for joints 1, 3 and the gripper), keeps the training-env loop stable (0.997 approach, 0.947 hold), and is backed up to /work/best_1. As a causal check on the link between oscillation and premature closing, I'll compute for each of the 20 target episodes how much of a7 at the trigger step comes from the five wrist/redundant joint velocities (a7 minus a7 with those velocities set to the training approach mean), and correlate that with the episode's trigger-distance excess over the matched training episode.

```python
trig_t=R[:,2].astype(int); trig_tr=R[:,1].astype(int)
vel_mean_tr=Otr_a[(dtr_a>0.02)&(dtr_a<0.1)][:,31:38].mean(0)          # approach-phase mean velocity in training
wr=[0,2,4,5,6]
shift=[]; excess=[]; wrist_anom=[]
for e in range(20):
    o=O_tg[e,trig_t[e]].copy(); a_base=act(Wd,o[None])[0,7]
    o2=o.copy(); o2[[31+j for j in wr]]=vel_mean_tr[wr]; a_cf=act(Wd,o2[None])[0,7]
    shift.append(a_base-a_cf)
    excess.append(np.linalg.norm(O_tg[e,trig_t[e],7:10])-np.linalg.norm(O_tr[e,trig_tr[e],7:10]))
    wrist_anom.append(np.abs(O_tg[e,trig_t[e]-20:trig_t[e],31+2]).mean())
shift=np.array(shift); excess=np.array(excess); wrist_anom=np.array(wrist_anom)
print("a7 contribution of wrist/redundant joint velocities at trigger (per ep):",shift.round(2))
print("trigger distance excess over matched train ep (m):",excess.round(3))
print("corr(a7 wrist-vel contribution, trigger dist excess) = %.2f ; corr(|qd2| in 20 steps before trigger, excess) = %.2f"%(np.corrcoef(shift,excess)[0,1],np.corrcoef(wrist_anom,excess)[0,1]))
print("mean shift %.3f ; mean excess %.4f m"%(shift.mean(),excess.mean()))
# same in TRAIN: does spontaneous wrist-velocity contribution predict trigger dist across the 100 train eps?
sh_tr=[];dist_tr=[]
for e in range(100):
    w=np.where((A_tr[e,:,7]>0)&(O_tr[e,:,56]>0.0385)&(np.arange(500)>20))[0]
    if len(w)==0: continue
    o=O_tr[e,w[0]].copy(); a_base=act(Wd,o[None])[0,7]; o2=o.copy(); o2[[31+j for j in wr]]=vel_mean_tr[wr]
    sh_tr.append(a_base-act(Wd,o2[None])[0,7]); dist_tr.append(np.linalg.norm(o[7:10]))
print("TRAIN (n=%d): corr(a7 wrist-vel contribution, trigger dist) = %.2f ; mean contribution %.3f"%(len(sh_tr),np.corrcoef(sh_tr,dist_tr)[0,1],np.mean(sh_tr)))
```