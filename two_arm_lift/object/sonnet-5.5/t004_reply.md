HYPOTHESIS: the target pot is larger. Its centre starts 1.4 cm higher (half-height 8.4 vs 7 cm), and the handles are 2.8 cm higher and 1.4 cm farther out along the handle axis (separation 33.8 vs 31 cm). The policy's reach and grasp probably still go to the training handle location and miss the handles.

The step-0 differences are geometric and identical across seeds: pot z +1.4 cm, handle z +2.8 cm, handles shifted outward radially by 1.4 cm each. Arm states and orientation are unchanged. This looks like a scaled pot model, and mass may also differ. Next I'll check where the grippers actually go. I'll compare the gripper-to-handle vector (obs 13-15 and 16-18) at the moment of grasp onset in training against the closest approach in target, and plot the distance over time. If the grippers stop about 2.8 cm below and 1.4 cm short of the handles in the target, the policy is following the old geometry. If they reach the handles but fail to hold, the cause is in grasping or lifting (mass, friction).

```python
def g2h(O, r):  # gripper-to-handle vector
    return O[..., 13:16] if r==0 else O[..., 16:19]
# training: vector at the step grasp first occurs (obs after step -> use obs at step+1)
pf_tr = tr['phase_first_step']; pf_tg=tg['phase_first_step']
for r in (0,1):
    v=[]
    for e in range(100):
        t=pf_tr[e,2+r]
        if t>=0 and t+1<500: v.append(g2h(O_tr[e,t+1],r))
    v=np.array(v); print('train robot',r,'g2h at grasp onset median',np.median(v,0).round(4),'std',v.std(0).round(4))
    # in training all steps with grasp true
    m = tr['phases'][:,:-1,2+r]
    vv = g2h(O_tr[:,1:],r)[m]
    print('  train g2h during grasp: median', np.median(vv,0).round(4))
    m2 = tg['phases'][:,:-1,2+r]
    vv2 = g2h(O_tg[:,1:],r)[m2]
    print('  target g2h during grasp: median', np.median(vv2,0).round(4), 'n', len(vv2))
# min distance in target vs train for each episode, and the g2h vector at the min distance
for e,s in enumerate(seeds_tg):
    i=idx[int(s)]
    out=[int(s), bool(tg['success'][e])]
    for r in (0,1):
        d_tg=np.linalg.norm(g2h(O_tg[e],r),axis=-1); d_tr=np.linalg.norm(g2h(O_tr[i],r),axis=-1)
        t=np.argmin(d_tg[:150]); out += [f'r{r} tgmin {d_tg[:150].min():.3f}@{t} v{g2h(O_tg[e,t],r).round(3)} trmin {d_tr[:150].min():.3f}']
    print(*out)
```