HYPOTHESIS: The target gripper closes about 2.5x more slowly (≈0.048 m/s total finger-gap speed vs ≈0.12 m/s in training). The policy's decision to start lifting/carrying is only weakly tied to the gripper state, so in the target it moves on while the fingers are still closing.

The counterfactual shows that the policy does read the gripper state, but weakly. Making it look as if the fingers are still closing at target speed (0.048 m/s) cuts the intended grip-site motion by about 25–35%, e.g. +y drops from 0.14 to 0.10 cm/step. A changed gap value alone has little effect (0.059 vs 0.065). The finger-velocity pathway therefore acts as a "still closing → wait" brake. Because the target fingers move 2.5x slower, the brake signal is 2.5x weaker than the policy experienced in training. Rescaling the gripper-velocity input columns of W0 by about 2.5 would be a physically motivated edit: the policy would read the target closing speed on the scale it learned. Before choosing it, I will sweep the closing velocity (0 to 0.2 m/s) and see how strongly the brake acts at each level. I will also replay target episodes with the velocity inputs scaled ×2.5 and look at the intended motion step by step after the close command. If the scaled version suppresses lift/carry in the target until the gap stops shrinking, and leaves motion after closing almost unchanged, the input-rescaling fix is promising. If the brake saturates at a modest reduction even at high speeds, I need a different pathway.

```python
# sweep of closing velocity effect on intended motion, train obs t0+6..t0+14 (gap kept actual)
def set_vel(obs,vel_total):
    o=obs.copy(); o[...,62]=-vel_total/2; o[...,63]=vel_total/2; return o
O=np.concatenate([tr['obs'][e,t0+6:t0+15] for e,t0 in closeT.items()])
base=intended(policy_act(W,O)).mean(0)
for v in [0,0.024,0.048,0.08,0.12,0.2,0.3]:
    print('closing vel',v,'intended',np.round(intended(policy_act(W,set_vel(O,v))).mean(0),3))
# what qvel values occur in train during closing (first 6 steps after close)?
vcl=np.concatenate([-(tr['obs'][e,t0:t0+7,62]-tr['obs'][e,t0:t0+7,63]) for e,t0 in closeT.items()])
print('train closing-vel (total) pct 10/50/90 during t0..t0+6:',np.round(np.percentile(vcl,[10,50,90]),3))
vcl2=np.concatenate([-(tg['obs'][i,first_close(tg,i):first_close(tg,i)+14,62]-tg['obs'][i,first_close(tg,i):first_close(tg,i)+14,63]) for i in range(20) if first_close(tg,i)])
print('target closing-vel (total) pct 10/50/90 t0..t0+13:',np.round(np.percentile(vcl2,[10,50,90]),3))
print('obs_mean/var gripper qvel', NORM['obs_mean'][62:64], NORM['obs_var'][62:64]) if 'obs_mean' in NORM else print(NORM.keys())
# timeline on target episodes: intended motion orig vs qvel-input x2.5
for s in [0,10,3]:
    i=int(np.where(tg['seed']==s)[0][0]); t0=first_close(tg,i); o=tg['obs'][i,t0:t0+20]
    a0=intended(policy_act(W,o)); o2=o.copy(); o2[:,62:64]*=2.5; a1=intended(policy_act(W,o2))
    g=o[:,60]-o[:,61]
    print(f"s{s} TG t0={t0}")
    for k in range(0,20,2): print(f"  +{k} gap{g[k]:.3f} orig {np.round(a0[k],2)}  vel*2.5 {np.round(a1[k],2)}")
```