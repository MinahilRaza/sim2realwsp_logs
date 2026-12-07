HYPOTHESIS: the environment difference enters the network almost entirely through the arm-dynamics inputs (joint_vel and joint_acc) at contact. Swapping only those 14 channels from target to train reproduces 0.122 of the 0.14 mean a7 difference and 0.130 of the 0.154 arm difference. Cube tilt, g2c and finger inputs contribute under 0.02. The target's contact response changes the arm's deceleration signature, which the policy uses as a cue ("I have arrived, close the gripper"). The effect is nearly unbiased in sign (signed Δa7 = +0.015), so it is noise-like and unpredictable.

For the absorbing stuck state ("closed on nothing", 5 of 9 train failures and target ep 15), I need a route out. The gripper command is likely effectively sign-driven and integrated, so only a few consecutive negative a7 values are needed. I'll check whether the combination of attenuated cube_quat x/y inputs and open fingers lets the learned approach logic take over, by counterfactual passes on the stuck states with open fingers, scaled q_xy, and zero velocities.

```python
cases = [('tg',15,325),('tr',22,413),('tr',57,348),('tr',65,346),('tr',89,409)]
print('stuck states: a7 / mean|arm|  [fingers closed (as recorded) | fingers open +-40mm | fingers +-30mm]')
for sc in [1.0,0.5,0.25,0.0]:
    outs=[]
    for nm_,e,t in cases:
        O = TG_O if nm_=='tg' else TR_O
        o=O[e,t].copy(); r=[]
        for f in [None,0.04,0.03]:
            o2=o.copy()
            if f is not None: o2[56]=f; o2[57]=-f
            a=act_with_W0cols(normalize(o2)[None],[3,4],sc)[0]; r.append(f'{a[7]:+.2f}/{np.abs(a[:7]).mean():.2f}')
        outs.append(' '.join(r))
    print(f'q_xy scale {sc}:', ' || '.join(outs))
# Is the gripper command integrated and sign-driven? Check finger velocity during FREE closing vs a7 (train, steps with fs>60mm, closing)
vel=[]; 
for e in range(100):
    fs=(TR_O[e,:,56]-TR_O[e,:,57]); 
    for t in range(60,130):
        if 0.05<fs[t]<0.075 and fs[t+1]<fs[t]-0.001:   # free closing
            vel.append((TR_A[e,t,7], (fs[t+1]-fs[t])*1000, (fs[t]-fs[t-1])*1000))
vel=np.array(vel); print('n free-closing samples', len(vel))
# bin by a7
for lo,hi in [(-1,0),(0,0.3),(0.3,0.6),(0.6,0.9),(0.9,1.01)]:
    m=(vel[:,0]>=lo)&(vel[:,0]<hi)
    if m.sum()>3: print(f'a7 in [{lo},{hi}): n={m.sum()}, next-step dFS mm mean {vel[m,1].mean():.2f}  prev-step dFS {vel[m,2].mean():.2f}')
```