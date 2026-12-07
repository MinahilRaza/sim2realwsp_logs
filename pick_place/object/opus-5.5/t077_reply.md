HYPOTHESIS: The carton is about 3.7 cm shorter. The policy's approach is tuned to the training carton's top: its descent follows proprioception and its close onset follows arm-deceleration and finger-feedback cues, so in about half of target initial states the fingers first close above the shorter carton's top.

The combined fix outperforms either part alone. F2 (3.7 cm) plus gated F1g at δ = 0.8 gives 95% good first closes with 3% above the top at the target height. Across half-heights from 5.0 to 8.1 cm it stays at 88–98%, and no episode fails to close. δ = 0.5 gives 88%/2%. Gated F1g alone needs δ = 1.5 and still leaves 9% above the top and 2% never closing; F2 alone reaches 67%/13%. One risk of a larger δ remains. At the moment of real contact the gate has only partly flipped (−0.6 to −0.45 at fingers 23–30 mm in training), so some reluctance is still active and could make the policy reopen instead of committing. I will measure, on recorded frames around contact (fingers 20–30 mm, within 3 steps of grasp onset, in training and target successes), how often the edited gripper command changes sign from close to open, for δ = 0.3, 0.5 and 0.8. A small change (a few percent) means commitment on contact is preserved; a large one would cap δ.

```python
def contact_frames(D):
    O=D['obs']; F=[]
    for i in range(O.shape[0]):
        g=D['phase_first_step'][i,1]
        if g<3: continue
        for t in range(g-2,min(g+5,500)):
            if 0.020<=O[i,t,60]<=0.030: F.append(O[i,t])
    return np.array(F)
for name,D in [('TRAIN',tr),('TARGET',tg)]:
    F=contact_frames(D); pre0=policy_forward(Worig,F)[5][:,7]
    print(name,'contact frames',len(F),'orig close frac',(pre0>0).mean().round(3),'pre-act pct10/50',np.percentile(pre0,[10,50]).round(2))
    for dl in [0.3,0.5,0.8]:
        pre1=policy_forward(make_F1g(Worig,dl),remap_h(F,DZH,dzm=DZM))[5][:,7]
        pre2=policy_forward(make_F1g(Worig,dl),F)[5][:,7]
        print(f'   delta {dl}: F2+F1g close frac {(pre1>0).mean():.3f} (close->open flips {((pre0>0)&(pre1<=0)).mean():.3f}) | F1g only close frac {(pre2>0).mean():.3f}')
# palm-limit check with upright carton filter
for name,D,top in [('train',tr,TOP_TR),('target',tg,TOP_TG)]:
    O=D['obs']; tl=tilt(O[:,:,10:14]); m=(np.linalg.norm(O[:,:,49:51]-O[:,:,7:9],axis=2)<0.015)&(O[:,:,60]>0.03)&(O[:,:,9]<0.9)&(O[:,:,8]<0)&(tl<5)
    dep=top-O[:,:,51]; print(name,'upright carton: depth with open fingers over carton pct99/max',np.percentile(dep[m],99).round(3),dep[m].max().round(3))
```