HYPOTHESIS: the target has lower friction between the finger pads and the handle (or a weaker grasp), so under pulling load the handle slides out of the fingers (fingers then close fully to 0.040) and the door is dragged less efficiently, while the policy's dithering gripper command (alternating open/close) never builds a firm grasp

Ep 4 shows the mechanism directly: at t=156–166 in the target the eef moves 1.5 cm sideways relative to the handle while the fingers close from 0.023 to 0.040 (handle lost); afterwards the door is dragged by the closed fingers hooking the lever, with ~25% less hinge per metre. In training the same pull keeps the handle between the fingers at 0.024. The policy's gripper command alternates in sign (+0.40, −0.28, +0.27, −0.29, −0.36) in both environments, which only works when friction is high. Before designing an edit I must know how the gripper command maps to finger motion (integrating/sign-based or proportional) and whether the policy's gripper output has a systematic bias; I will regress finger displacement on the command in free-motion steps and look at the distribution of gripper commands in each task phase.

```python
# gripper controller mapping: during free finger motion (t<20, no contact), relate delta qpos to action
xs=[];ys=[]
for e in range(100):
    o=tr['obs'][e]; a=tr['actions'][e]
    for t in range(0,20):
        xs.append(a[t,7]); ys.append(o[t+1,60]-o[t,60])
xs=np.array(xs); ys=np.array(ys)
for lo,hi in [(-1,-0.9),(-0.9,-0.5),(-0.5,-0.1),(-0.1,0.1),(0.1,0.5),(0.5,0.9),(0.9,1.01)]:
    m=(xs>=lo)&(xs<hi)
    print(f'a in [{lo},{hi}): n={m.sum()}, mean dq={ys[m].mean():+.5f}, std={ys[m].std():.5f}')
# gripper action distribution by phase in training: approach (dist>0.05), grasp/turn (handle<1.5 & dist<0.05), pull (handle>1.5)
def phase_masks(o):
    d=np.linalg.norm(o[:,10:13],axis=1); hq=o[:,13]; hinge=o[:,6]
    return {'approach':d>0.05, 'grasp/turn':(d<=0.05)&(hq<1.5), 'pull':(hq>=1.5)&(hinge<0.3), 'open':hinge>=0.3}
for name,data,E in [('train',tr,100),('target',tg,20)]:
    acc={k:[] for k in ['approach','grasp/turn','pull','open']}
    for e in range(E):
        o=data['obs'][e]; a=data['actions'][e]; pm=phase_masks(o)
        for k,m in pm.items(): acc[k].append(a[m,7])
    for k in acc:
        v=np.concatenate(acc[k]); print(name,k,'n=',len(v),'mean=%.3f frac>0=%.3f frac=+1=%.3f frac=-1=%.3f'%(v.mean(),(v>0).mean(),(v>=0.999).mean(),(v<=-0.999).mean()))
```