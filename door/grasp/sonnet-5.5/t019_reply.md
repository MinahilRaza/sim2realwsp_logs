HYPOTHESIS: the target gripper holds the lever with less force or friction, so during the early pull the hand slides along the lever instead of dragging it with it (hand–handle offset changes by +1.2 cm in y and +0.4 cm in z, finger 1 is pushed to its limit). The door speed is the same as in training, so the door is not what changed.

Door opening speed in aligned windows is the same in both environments (0.0053 and 0.0047 rad/step in the first 10 steps, then equal or faster in the target), so the door itself does not resist more. Meanwhile the hand–handle offset in y grows from −0.008 to −0.020 in the target, and finger 1 goes to its limit. To confirm that it is the contact that differs and not the arm commands, I'll compare world-frame motion of the eef and the handle in the aligned pull window: if the eef moves the same but the handle follows less, then the grip transmits less.

```python
# world-frame motion of eef and handle, aligned at t_h, offsets 0..40
def disp(O,S,eps,lo,hi,sl):
    return np.array([O[i,S[i,1]+hi,sl]-O[i,S[i,1]+lo,sl] for i in eps if S[i,1]+hi<500])
for nm,sl in [('eef_pos',slice(49,52)),('handle_pos',slice(3,6)),('door_pos',slice(0,3))]:
    for lo,hi in [(0,20),(0,40),(40,80)]:
        a=disp(O_tr,S_tr,ok_tr_eps,lo,hi,sl); b=disp(O_tg,S_tg,ok_tg_eps,lo,hi,sl)
        print(f"{nm:10s} t_h+{lo}..{hi}: train mean {np.round(a.mean(0),4)} sd {np.round(a.std(0),4)} | target mean {np.round(b.mean(0),4)} sd {np.round(b.std(0),4)}")
# commanded arm action in the window: mean action vector (7 joints) train vs target
def mean_act(A,S,eps,lo,hi):
    return np.array([A[i,S[i,1]+lo:S[i,1]+hi,:7].mean(0) for i in eps if S[i,1]+hi<500]).mean(0)
print("mean arm action t_h+0..40  train",np.round(mean_act(A_tr,S_tr,ok_tr_eps,0,40),3)); print("                         target",np.round(mean_act(A_tg,S_tg,ok_tg_eps,0,40),3))
print("mean arm action t_h-30..0  train",np.round(mean_act(A_tr,S_tr,ok_tr_eps,-30,0),3)); print("                         target",np.round(mean_act(A_tg,S_tg,ok_tg_eps,-30,0),3))
```