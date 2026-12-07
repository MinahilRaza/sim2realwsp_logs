HYPOTHESIS: The carton is about 3.6 cm shorter. The policy starts closing the gripper at about the same time step and absolute hand height in both environments (seed 1: fingers start closing at t96–100 in both), so with the shorter carton the fingers close 1–3 cm above or at its top and miss. The close trigger seems to depend mostly on horizontal alignment and approach dynamics rather than on how deep the hand is below the carton top.

The binned check was inconclusive. Restricting to frames with open fingers excludes the decisive moments, and the dithering gripper command averages out near zero. The remap changed the mean gripper command by at most 0.05. I will now measure directly how the gripper output and the vertical velocity command at the premature-close frames (seeds 1, 4, 35, t92–t100) respond to perceived hand-height shifts from −5 to +8 cm. I will apply the joint, eef and carton shifts together through the FK-based remap, and I will also apply each input group separately. If even large perceived-height shifts leave the close command unchanged, the policy does not use height for this decision, and fix A (perception remap) cannot work. I would then need a fix acting on the close pathway itself.

```python
def remap_h(obs, dzh, dzm=None, parts=('j','e','m')):
    dzm = dzh*DZ_M/DZ_H if dzm is None else dzm
    o=obs.copy().reshape(-1,64)
    dq=dq_mn.mean(0)*dzh/0.01
    if 'j' in parts:
        o[:,14:21]+=dq; c,s=o[:,21:28].copy(),o[:,28:35].copy()
        o[:,21:28]=c*np.cos(dq)-s*np.sin(dq); o[:,28:35]=s*np.cos(dq)+c*np.sin(dq)
    R=Rr.from_quat(o[:,52:56]).as_matrix(); first=np.all(o[:,0:3]==0,axis=1)
    if 'e' in parts: o[:,51]+=dzh; o[:,0:3]+=np.einsum('nji,j->ni',R,np.array([0,0,-dzh]))
    if 'm' in parts: o[:,9]+=dzm; o[:,0:3]+=np.einsum('nji,j->ni',R,np.array([0,0,dzm]))
    o[first,0:3]=0
    return o.reshape(obs.shape)
crit_frames={1:range(92,101,2),4:range(90,99,2),35:range(88,97,2)}
for s,rg in crit_frames.items():
    i=list(seeds_tg).index(s); o=To[i,list(rg)]
    print('seed',s,'steps',list(rg))
    for dzh in [-0.05,0,0.036,0.08]:
        for parts in [('j','e','m'),('j',),('e','m')]:
            a=policy_act(W,remap_h(o,dzh,parts=parts)); v=(0.05*a[:,:7])@Jm[:7,:]+Jm[7]
            pg=pre_grip(remap_h(o,dzh,parts=parts))
            print(f"   dzh {dzh:+.3f} parts {''.join(parts):4s} grip_pre {np.round(pg,2)} vz {np.round(v[:,2]*1000,1)}")
```