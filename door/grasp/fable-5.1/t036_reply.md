HYPOTHESIS: the weak target gripper cannot complete finger-1 opening against an obstacle near the handle (the door face is 10 cm away, so it is the handle/lever itself), so the hand wedges with finger 2 fully open and finger 1 half open; the policy has no response to this never-seen state and dithers; the weak pinch also slips during pulls

The door panel centre lies 11.6 cm along the finger axis, so the door face is not what blocks finger 1 at 2.3–3.4 cm; the obstacle is the handle itself, and the training policy relies on finger force to get past it. Rather than keep reverse-engineering the geometry, I will characterise the wedge as a state the policy can detect: finger asymmetry q0+q1 (finger 2 open, finger 1 not) is strongly negative in the wedges (ep 5: −0.019). I will check that this signature never occurs in normal training operation (distribution of q0+q1 over all 50 000 training steps and by phase), and see what the recorded policy outputs in those states, to judge whether a recovery pathway (e.g. close the gripper to pinch and proceed, or retract) is identifiable and safe.

```python
asym_tr=tr['obs'][:,:,60]+tr['obs'][:,:,61]; asym_tg=tg['obs'][:,:,60]+tg['obs'][:,:,61]
print('train q0+q1 percentiles [0.1,1,5,50,95,99,99.9]:', np.round(np.percentile(asym_tr,[0.1,1,5,50,95,99,99.9]),4))
print('train: fraction of steps with q0+q1 < -0.005: %.4f ; < -0.01: %.5f ; < -0.015: %.5f'%((asym_tr<-0.005).mean(),(asym_tr<-0.01).mean(),(asym_tr<-0.015).mean()))
# where do negative asym steps occur in training (episode, t, handle)?
idx=np.argwhere(asym_tr<-0.008); print('train steps with asym<-0.008: n=',len(idx),' episodes:',np.unique(idx[:,0])[:20])
for e in np.unique(idx[:,0])[:6]:
    tt=idx[idx[:,0]==e,1]; print('  ep',e,'t range',tt.min(),tt.max(),'n',len(tt),'handle at those t', np.round(tr['obs'][e][tt,13].mean(),3),'succ',int(tr['success'][e]),'q0,q1 mean',np.round(tr['obs'][e][tt,60:62].mean(0),4))
print('target: per-episode min asym and #steps < -0.008:')
for e in range(20):
    print(e, round(asym_tg[e].min(),4), int((asym_tg[e]<-0.008).sum()), 'succ', int(tg['success'][e]))
```