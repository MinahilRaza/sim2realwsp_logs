HYPOTHESIS: The handle position reported in the target is displaced relative to the door by roughly +1 cm in x, with 3 mm of z jitter that is absent in training. I don't yet know whether the handle is physically displaced or whether handle_pos is a biased reading.

The distinguishing test uses the moment the gripper makes contact. At the first handle motion the true eef-to-handle offset should be about the same in both environments. If the target's handle_to_eef at contact is shifted by about 1 cm, then handle_pos is a biased reading. If the offset is the same, the handle really is displaced. I'll also check the step-to-step noise in handle_pos while the handle is stationary, and the offset in the door's frame.

```python
hp_tr, hp_tg = f(O_tr,'handle_pos'), f(O_tg,'handle_pos')
# stationary-phase noise: first 8 steps, step-to-step diffs of handle-door
for nm,O in [('train',O_tr),('target',O_tg)]:
    hd = f(O,'handle_pos')-f(O,'door_pos')
    print(nm,'std over first 8 steps (within ep) of handle-door:', hd[:,:8].std(1).mean(0).round(5))
# contact moment: first step where |handle_qpos|>0.05
def first_idx(O, thr=0.05):
    q = np.abs(f(O,'handle_qpos')[...,0])
    return np.array([np.argmax(q[e]>thr) if (q[e]>thr).any() else -1 for e in range(len(q))])
i_tr, i_tg = first_idx(O_tr), first_idx(O_tg)
print('first handle motion step train', i_tr); print('target', i_tg)
h2e_tr = np.array([f(O_tr,'handle_to_eef_pos')[e,i_tr[e]-1] for e in range(20)])
h2e_tg = np.array([f(O_tg,'handle_to_eef_pos')[e,i_tg[e]-1] for e in range(20)])
print('handle_to_eef at contact train mean/std', h2e_tr.mean(0).round(4), h2e_tr.std(0).round(4))
print('handle_to_eef at contact target mean/std', h2e_tg.mean(0).round(4), h2e_tg.std(0).round(4))
# door-frame offset: yaw from train handle-door minus base angle
hd_tr0 = (hp_tr-f(O_tr,'door_pos'))[:,0]; hd_tg0=(hp_tg-f(O_tg,'door_pos'))[:,0]
base = np.arctan2(hd_tr0[:,1],hd_tr0[:,0]).mean()
th = np.arctan2(hd_tr0[:,1],hd_tr0[:,0]) - base
print('implied yaw range', th.min().round(3), th.max().round(3))
c,s = np.cos(-th), np.sin(-th)
def to_door(v): return np.stack([c*v[:,0]-s*v[:,1], s*v[:,0]+c*v[:,1], v[:,2]],1)
dd_door = to_door(hd_tg0-hd_tr0)
print('offset in door frame mean/std', dd_door.mean(0).round(4), dd_door.std(0).round(4))
print('corr with yaw', [np.corrcoef(th, dd_door[:,k])[0,1].round(2) for k in range(3)])
print('corr of world offset with train door_pos (x,y)', [np.corrcoef(f(O_tr,'door_pos')[:,0,k], (hd_tg0-hd_tr0)[:,j])[0,1].round(2) for k in range(2) for j in range(2)])
```