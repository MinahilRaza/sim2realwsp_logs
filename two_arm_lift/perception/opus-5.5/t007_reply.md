HYPOTHESIS: The target's pot-position sensor is biased by about +1 cm in world x and has about 3 mm of white noise; the pot itself is where it is in training. The policy therefore misjudges where the handles are (laterally for both arms), with noisy jitter on top.

The reward test is decisive. The training rewards are reproduced exactly from the observations (error 3e-8). In the target, assuming bias (0, 0, 0) gives a mean error of 0.0051, bias (+0.01, 0, 0) gives 0.0026 (the remainder fits noise), and bias (-0.01, 0, 0) gives 0.0084. So the true handle positions equal the observed ones minus about 1 cm in x. Next I will (1) estimate the bias vector more precisely with a small grid fit of the reward model, which is a model of the data and not of the weights, (2) check whether any other observation field is corrupted, using internal consistency: cos/sin vs joint_pos, joint_vel vs differences of joint_pos, eef vs gripper_to_handle, and (3) check whether the noise is white (lag-1 autocorrelation at rest). If only the pot-derived fields are off, the fix can be confined to the input weights of those 15 columns.

```python
# 1) refine bias via grid on reward-model residual (data model)
best=None
for bx in np.arange(0.006,0.0141,0.001):
    for by in np.arange(-0.004,0.0041,0.002):
        for bz in np.arange(-0.004,0.0041,0.002):
            b=np.array([bx,by,bz]); err=np.concatenate([fit_err(tg,e,b) for e in range(20)]).mean()
            if best is None or err<best[0]: best=(err,b)
print('best bias', best[1].round(4), 'err', round(best[0],5))
# 2) consistency of other fields
for D,nm in [(tr,'train'),(tg,'target')]:
    o=D['obs'][:20] if nm=='train' else D['obs']
    c0 = np.abs(np.cos(o[...,19:26])-o[...,26:33]).max(); s0=np.abs(np.sin(o[...,19:26])-o[...,33:40]).max()
    c1 = np.abs(np.cos(o[...,69:76])-o[...,76:83]).max()
    # gripper_to_handle vs handle - eef
    g0c = np.abs(o[...,13:16]-(o[...,7:10]-o[...,54:57])).max()
    g1c = np.abs(o[...,16:19]-(o[...,10:13]-o[...,104:107])).max()
    # joint vel vs finite diff (20 Hz)
    fd = (o[:,1:,19:26]-o[:,:-1,19:26])*20; jv = o[:,1:,40:47]
    corr = np.corrcoef(fd.ravel(), jv.ravel())[0,1]
    resid = np.abs(fd-jv).mean()
    print(nm, 'cos err',c0,'sin err',s0,'cos1',c1,'g0 cons',g0c,'g1 cons',g1c,'jv~fd corr',round(corr,4),'mean|fd-jv|',round(resid,4))
# 3) whiteness of noise at rest (steps 0-11)
dd=[]
for i,s in enumerate(seeds_tg):
    d = tg['obs'][i,:12,0:3]-tr['obs'][s,0,0:3]-np.array([0.0098,0,0]); dd.append(d)
dd=np.array(dd)
lag1=[np.corrcoef(dd[:,:-1,k].ravel(), dd[:,1:,k].ravel())[0,1] for k in range(3)]
print('lag1 autocorr of rest noise', np.round(lag1,3), 'pooled std', dd.reshape(-1,3).std(0).round(4))
print('corr between axes', np.round(np.corrcoef(dd.reshape(-1,3).T),3))
```