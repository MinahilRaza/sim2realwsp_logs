HYPOTHESIS: The target gripper's integrated command runs about 3x slower. Fingers open 16–22 steps after the open command instead of 4–7, so the release lands about 13 steps later along the -x sweep. Closing contact is also late, so the finger-speed brake on carry onset is under-read.

The corrected integrator model now reproduces the recorded release timing at c=0: median shift -1 in training and 0 in the target. That makes it a usable offline check for any edit to the a7 row.

The unit-235 gated lead advances release by a median of about 6 steps at c=1–1.5, against the roughly 12 needed. It is uneven: some episodes gain 18–27 steps. In training it causes 5–7 opens before carry onset, though landings stay inside.

The landing model is also off. At c=0 it predicts only 4 of 8 target landings inside, but 6 of those 8 episodes actually succeeded. The landing offset I applied came from training, measured at a different reference step.

This run recalibrates the landing offset in each environment at the same reference I use for prediction (finger-open step + 2). It then prints a per-episode view of the 8 target carries at c = 0, 1, 1.5, 2. The model is credible if it now classifies the recorded target outcomes correctly at c=0 (6 inside, seeds 4 and 17 outside). Then I can judge whether the u235 lead moves seeds 4 and 17 inside without pushing the successes out.

```python
def land_cal(d, eps):
    offs=[]
    for e in eps:
        o,a,ph=d['obs'][e],d['actions'][e],d['phases'][e]; t0=open_cmd(o,a,ph)
        if t0<0: continue
        tf=finger_open_step(o,t0)
        if tf<0: continue
        fz=o[-1,9]
        if fz>0.79: offs.append(o[-1,7:9]-o[min(tf+2,499),7:9])
    return np.array(offs)
Otr=land_cal(tr,range(100)); Otg=land_cal(tg,range(20))
print("offset@tf+2 TRAIN n",len(Otr),"med",np.round(np.median(Otr,0),3),"x p10-90",np.round(np.percentile(Otr[:,0],[10,90]),3))
print("offset@tf+2 TARGET n",len(Otg),"med",np.round(np.median(Otg,0),3),"x vals",np.round(Otg[:,0],3))
LANDE={'TRAIN':np.median(Otr,0),'TARGET':np.median(Otg,0)}
d,eps,s,uc=P['TARGET']
for e in eps:
    o,a,ph=d['obs'][e],d['actions'][e],d['phases'][e]; t0=open_cmd(o,a,ph)
    if t0<0: continue
    tf_rec=finger_open_step(o,t0); h1=H1[('TARGET',e)]; g=d['phase_first_step'][e][1]
    line=f"seed {d['seed'][e]:2d} succ {int(d['success'][e])} final ({o[-1,7]:+.3f},{o[-1,8]:+.3f},{o[-1,9]:.2f}) |"
    for c in [0,1.0,1.5,2.0]:
        z7=h1@W0o['W2'][7]+W0o['b2'][7]-c*(h1[:,235]+0.99)
        tf,_=pred_open2(np.clip(z7,-1,1),g,tf_rec,s,uc); xy=o[min(tf+2,499),7:9]+LANDE['TARGET']
        line+=f" c{c}:{tf-tf_rec:+3d} ({xy[0]:+.3f},{xy[1]:+.3f}){'*' if inside(xy) else ' '}"
    print(line)
```