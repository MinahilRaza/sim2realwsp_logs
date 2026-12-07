HYPOTHESIS: in the target the arm's 2-step command delay and halved stiffness make the policy's reach loop sluggish/oscillatory, so the hand hovers 6–8 cm above the carton (vz≈0) instead of continuing to descend as it does in training during finger closure; the policy, seeing a stationary hand at a height where it would normally already be closing, closes on the carton's top edge or off-centre, and the grasp fails.

In training the policy's close decision crosses zero around d_z≈0.085 m while the hand is still descending at ≈0.035 m/s, so the fingers close around d_z≈0.055; in the target the hand is almost stationary (vz≈−0.004 m/s) in the 0.06–0.08 band and the policy's pre-activation there is +1.1, i.e. it closes with the hand too high and slower. I now need to see why the hand hovers: whether the joint actions in the target oscillate (delay-induced bang-bang limit cycle, visible as frequent sign flips of a0–a6 while the hand barely moves) or are simply too weak/unsaturated. I will compute per-joint sign-flip rates and mean |a| during the approach in both environments, plus the eef lateral speed and position jitter; frequent flips with low net motion would confirm an oscillatory loop and point toward a damping/anticipation edit, whereas saturated-but-slow actions would point to a gain edit.

```python
def approach_stats(o,a,pf):
    flips=np.zeros(7); mag=np.zeros(7); sat=np.zeros(7); n=0; jit=[]; spd=[]
    for e in range(o.shape[0]):
        t1=pf[e,1] if pf[e,1]>0 else 200
        seg=a[e,30:t1,:7]; flips+= (np.sign(seg[1:])!=np.sign(seg[:-1])).sum(0); mag+=np.abs(seg).sum(0); sat+=(np.abs(seg)>0.99).sum(0); n+=len(seg)
        p=o[e,30:t1,ep_pos]; v=np.diff(p,axis=0)*20; spd.append(np.linalg.norm(v[:,:2],axis=1).mean())
        # jitter: path length / net displacement in xy over the last 30 steps before t1
        q=p[-30:,:2]; jit.append(np.linalg.norm(np.diff(q,axis=0),axis=1).sum()/max(np.linalg.norm(q[-1]-q[0]),1e-3))
    print(' flip rate', np.round(flips/n,3)); print(' mean |a|', np.round(mag/n,2)); print(' sat rate', np.round(sat/n,2))
    print(' mean xy speed (m/s)', np.round(np.mean(spd),3), ' xy path/net last30', np.round(np.median(jit),2))
print('TRAIN'); approach_stats(tr['obs'],tr['actions'],tr['phase_first_step'])
print('TARGET'); approach_stats(tg['obs'],tg['actions'],tg['phase_first_step'])
# look at joint actions and velocities of target ep 9, steps 60-100 (hovering phase) vs train ep 9 steps 45-70
for name,o,a,e,t0,t1 in [('train',tr['obs'],tr['actions'],9,45,72),('target',tg['obs'],tg['actions'],9,60,110)]:
    print(name,'ep',e)
    for t in range(t0,t1,2):
        print(f'{t:3d} a:', ' '.join(f'{v:+.2f}' for v in a[e,t,:7]), '| v:', ' '.join(f'{v:+.2f}' for v in o[e,t,jv]), f'| eefz {o[e,t,ep_pos][2]:.3f}')
```