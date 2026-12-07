HYPOTHESIS: the policy reads the task phase and gripper timing from the joint-velocity pattern; the target arm's 2-step delay and ~0.72× speed make these readings out of distribution (approach speeds 0.21–0.24 rad/s vs 0.29–0.36 in all training phases), causing premature closes; a possibly faster gripper in the target would aggravate this.

Rescaling the velocity inputs by 1.39 brings the target's joint-speed norms (0.21–0.24) back into the training range (0.29–0.36) and removes all but two of the premature commits on recorded states, while the training commit step/height is essentially unchanged (median shift 0, height 0.053 m); larger scales add nothing for the two residual cases but increase the action changes and release delay, so 1.39 (=1/0.72, the measured speed ratio) is the physically motivated choice. Before saving I want to check one more possible environment difference that the earlier linear fit hinted at: the finger closing speed per step (the regression coefficient on finger position was 3.6× larger in the target). I will measure finger displacement per step conditioned on the gripper command sign in both environments; if the target gripper closes faster, that shortens the time the hand has to finish its descent and would justify an additional edit (e.g. a gripper bias shift making the close commitment require more evidence), which I will evaluate on the same metrics.

```python
def finger_speed(o,a):
    f=o[:,:-1,gq][...,0]; fn=o[:,1:,gq][...,0]; df=fn-f; a7=a[:,:-1,7]
    for k in [0,1,2]:  # lag
        if k>0: s=a[:,:-1-k,7]; d=df[:,k:]
        else: s=a7; d=df
        close=(s>0.5)&(f[:, k:]>0.03); open_=(s<-0.5)&(f[:,k:]<0.03)
        print(f'  lag {k}: d fing per step | closing(fing>0.03): mean {d[close].mean():+.5f}  median {np.median(d[close]):+.5f} | opening(fing<0.03): mean {d[open_].mean():+.5f} median {np.median(d[open_]):+.5f}')
print('TRAIN'); finger_speed(tr['obs'],tr['actions']); print('TARGET'); finger_speed(tg['obs'],tg['actions'])
# finger trajectory after a committed close: train vs target (first 12 steps after commit)
def fing_after_commit(o,a,n):
    out=[]
    for e in range(n):
        c=first_commit(a[e])
        if c>0 and c+12<500: out.append(o[e,c:c+12,gq][:,0])
    return np.array(out)
print('train fing after commit (mean over eps):', np.round(fing_after_commit(tr['obs'],tr['actions'],100).mean(0),4))
print('target fing after commit:', np.round(fing_after_commit(tg['obs'],tg['actions'],20).mean(0),4))
# pre7 margin in training during the first 10 steps after commit, and in carry
p7tr=pre7(tr['obs'],W)
m=[p7tr[e,first_commit(tr['actions'][e]):first_commit(tr['actions'][e])+10] for e in range(100) if first_commit(tr['actions'][e])>0]
m=np.concatenate(m); print('train pre7 after commit: percentiles 5,25,50:', np.round(np.percentile(m,[5,25,50]),2))
print('train pre7 during hold/lift+carry percentiles 1,5,25:', np.round(np.percentile(p7tr[(lab_tr==2)|(lab_tr==3)],[1,5,25]),2))
```