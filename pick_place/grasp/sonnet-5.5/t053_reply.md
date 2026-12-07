HYPOTHESIS: The target gripper's command slews about 3–4x more slowly. Grasp fails because the learned finger-velocity brake sees only about 1/3 of the closing speed it was trained on. Release is delayed by about 10–15 steps, so the moving arm carries the carton toward or past the compartment's −x edge.

A uniform shift of the gripper output bias is a poor release fix. A −2.0 shift gives a median 12-step lead, but the close command at grasp is delayed by a median 9 steps (p90 21). Spurious "open" steps during holding grow from 10 to 23 of 77 episodes, and the lead has a long tail (p90 49 steps, i.e. some releases mid-carry). I am rejecting it. Grasp failures are 8 of the 10 recorded target failures, so I will build and validate the grasp fix first: rescale the finger-velocity input columns of W0 (62–63) by k, with the matching b0 correction. To choose k from physics rather than by tuning, I will measure the peak free-closing finger speed in training vs the target's ramp speed. I will then check that with this k, the intended arm motion during target closing matches the "waiting" motion the training policy shows in its own closing window. If the training-env closing window and the scaled target closing window give similar intended motion (near-zero +y/up drive until contact), the edit restores the learned behaviour.

```python
print('clip_obs',NORM['clip_obs'],'eps',NORM['epsilon'])
def close_speed(d,e,t0,n):
    o=d['obs'][e]; v=-(o[t0:t0+n,62]-o[t0:t0+n,63]); g=o[t0:t0+n,60]-o[t0:t0+n,61]; return v,g
pk_tr=[];pk_tg=[];lin_tg=[]
for e,t0 in closeT.items():
    v,g=close_speed(tr,e,t0,8)
    if g[0]>0.075: pk_tr.append(v.max())
for i in range(20):
    t0=first_close(tg,i)
    if t0 is None: continue
    v,g=close_speed(tg,i,t0,14)
    if g[0]>0.075: pk_tg.append(v.max()); lin_tg.append(np.median(v[3:12]))
print('train peak free-closing speed (total, m/s): median %.3f p10 %.3f p90 %.3f n %d'%(np.median(pk_tr),np.percentile(pk_tr,10),np.percentile(pk_tr,90),len(pk_tr)))
print('target peak: median %.3f, ramp median %.3f n %d'%(np.median(pk_tg),np.median(lin_tg),len(pk_tg)))
# also from gap differences (position-based speed)
dtr=[];dtg=[]
for e,t0 in closeT.items():
    g=tr['obs'][e,t0:t0+8,60]-tr['obs'][e,t0:t0+8,61]
    if g[0]>0.075: dtr.append(-np.diff(g).max()*20)
for i in range(20):
    t0=first_close(tg,i)
    if t0 is None: continue
    g=tg['obs'][i,t0:t0+14,60]-tg['obs'][i,t0:t0+14,61]
    if g[0]>0.075: dtg.append(-np.diff(g).max()*20)
print('gap-based peak closing speed: train median %.3f, target median %.3f, ratio %.2f'%(np.median(dtr),np.median(dtg),np.median(dtr)/np.median(dtg)))
```