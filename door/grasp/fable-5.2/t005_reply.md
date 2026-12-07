HYPOTHESIS: Something about the grasp differs in the target: the gripper stops closing at a width of about 0.040 m (it reaches 0.017-0.036 m in training) and the grip site sits about 1 cm farther from the handle while pulling, so the hold on the handle is weaker and the handle and door slip back.

The door and handle traces show a consistent pattern: in the target the handle turns and the door opens slightly later, final hinge angles sit about 0.01 rad lower, and in some episodes the handle angle creeps back from 1.571 and the door sags (episode 1 fails this way). The clearest systematic difference is in the gripper: late in every target episode the finger opening is 0.040-0.041 m, and the eef-to-handle distance is about 0.035 m instead of 0.025-0.028 m. That could mean a thicker handle, a weaker or limited gripper, or a changed finger. I will now examine the two finger joints separately along with the gripper command a[7] across both datasets: the range each finger reaches, whether the command is saturated at close, and finger velocity for a given command before contact. If the fingers hit a hard floor near 0.020 m each in the target under a full close command while training goes below that, the gripper (or handle size) is the changed element.

```python
g_tr = To[:,:,60:62]; g_tg = Go[:,:,60:62]
print('finger0 range train', g_tr[...,0].min(), g_tr[...,0].max(), ' target', g_tg[...,0].min(), g_tg[...,0].max())
print('finger1 range train', g_tr[...,1].min(), g_tr[...,1].max(), ' target', g_tg[...,1].min(), g_tg[...,1].max())
print('per-episode min finger0 (target):', g_tg[...,0].min(1).round(4))
print('per-episode min finger0 (train20):', g_tr[:20,:,0].min(1).round(4))
print('per-episode max finger1 (target):', g_tg[...,1].max(1).round(4))
print('per-episode max finger1 (train20):', g_tr[:20,:,1].max(1).round(4))

# gripper command statistics by phase
def phase_stats(O, A, name):
    for lo,hi in [(0,40),(40,100),(100,160),(160,250),(250,500)]:
        a7 = np.clip(A[:,lo:hi,7],-1,1)
        w = O[:,lo:hi,60]-O[:,lo:hi,61]
        print(f'{name} t[{lo},{hi}) a7 mean {a7.mean():+.3f} frac>0.9 {np.mean(a7>0.9):.2f} frac<-0.9 {np.mean(a7<-0.9):.2f} width mean {w.mean():.4f} min {w.min():.4f}')
phase_stats(To[:20], Ta[:20], 'train ')
phase_stats(Go, Ga, 'target')

# detail of one matched episode around grasp
i=3
for t in range(120,260,10):
    print(t, 'TR a7 %+.2f f0 %.4f f1 %.4f v %+.3f %+.3f | TG a7 %+.2f f0 %.4f f1 %.4f v %+.3f %+.3f' % (
        Ta[i,t,7], To[i,t,60], To[i,t,61], To[i,t,62], To[i,t,63], Ga[i,t,7], Go[i,t,60], Go[i,t,61], Go[i,t,62], Go[i,t,63]))
```