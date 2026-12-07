HYPOTHESIS: The carton is about 3.7 cm shorter. The policy's approach is tuned to the training carton's top: its descent follows proprioception and its close onset follows arm-deceleration and finger-feedback cues, so in about half of target initial states the fingers first close above the shorter carton's top.

The weight implementation does not yet reproduce the remap reference closely enough. 18% of frames differ by more than 0.05 in some action, with maxima up to 0.53. The likely culprits are the constant mean-direction approximation of the milk_to_eef shift, clipping of the joint-7 inputs, and the first step, where milk_to_eef is zero. I will attribute the discrepancy by building references that use each approximation in turn. The direction approximation is checked with a remap using the same mean direction, the first-step effect by excluding step 0, and clipping by comparing with a reference that clips the shifted inputs. If the mean-direction approximation is responsible, I will check whether the network is unusually sensitive to milk_to_eef in particular phases. I would then either drop the milk_to_eef part of the remap, which is only about 1.85 cm of relative shift, or keep it, depending on which is closer to the exact physical remap in the surrogate.

```python
def remap_meandir(obs, dzh=DZH, dzm=DZM):
    o=remap_h(obs,dzh,dzm=dzm,parts=('j',))  # joints only
    o=o.reshape(-1,64).copy(); o[:,51]+=dzh; o[:,9]+=dzm; o[:,0:3]+=(dzm-dzh)*EZG
    return o.reshape(obs.shape)
step_idx=np.r_[np.tile(np.arange(500),100),np.tile(np.arange(500),20)]
W1g=make_F1g(Worig,0.8)
ref2=policy_forward(W1g,remap_meandir(allO))[5]
d2=np.abs(np.clip(new,-1,1)-np.clip(ref2,-1,1))
print('vs mean-direction reference (isolates clipping): max',d2.max(0).round(4),' frac>0.05',(d2.max(1)>0.05).mean())
d_dir=np.abs(np.clip(ref,-1,1)-np.clip(ref2,-1,1))
print('exact-dir vs mean-dir remap: max',d_dir.max(0).round(3),' frac>0.05',(d_dir.max(1)>0.05).mean(), ' excluding step0 frac',(d_dir.max(1)[step_idx>0]>0.05).mean())
# where (which phase) are the direction-sensitive frames?
ph_all=np.r_[tr['phases'].reshape(-1,6),tg['phases'].reshape(-1,6)]
big=d_dir.max(1)>0.05
print('share of big-diff frames by: step0',(step_idx[big]==0).mean().round(3),' grasped',ph_all[big,1].mean().round(3),' lifted',ph_all[big,2].mean().round(3))
# sensitivity: how much do actions change if milk_to_eef shift removed entirely
ref3=policy_forward(W1g,remap_h(allO,DZH,dzm=DZM,parts=('j','e')))  # j,e only: e part shifts eef z AND rel by -dzh
```