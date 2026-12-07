HYPOTHESIS: In the target the handle is much harder to turn (higher friction, stiffness or damping on the handle joint); the policy's usual push doesn't rotate it, so the latch never releases.

Trajectories split at the first gripper–handle contact (t* = 17–61). At that step the handle starts rotating in training, but in the target it stays at its rest angle. The divergence comes from handle dynamics, not the arm. Next I'll look at whole-episode behaviour: max |handle_qpos|, max hinge angle, final distance to the handle, and gripper use in both sets. I also want to see how the 2 target successes differ from the failures. If the handle turns slowly or only partially in the target, that would support a stiffer/frictional handle. If it never turns at all, a much higher turn threshold or locked handle is more likely.

```python
def summ(O, A, idx):
    rows=[]
    for e in idx:
        hq = O[e,:,13]; hg = O[e,:,6]; d = np.linalg.norm(O[e,:,10:13],axis=1)
        t_open = np.argmax(hg>0.3) if (hg>0.3).any() else -1
        rows.append(dict(e=e, maxhandle=np.abs(hq).max().round(3), hq_sign=np.sign(hq[np.abs(hq).argmax()]), t_h05=(np.argmax(np.abs(hq)>0.5) if (np.abs(hq)>0.5).any() else -1),
                         maxhinge=hg.max().round(3), t_open=t_open, final_hinge=hg[-1].round(3), mind=d.min().round(3), meand=d[100:].mean().round(3),
                         grip=A[e,:,7].mean().round(2), gq=O[e,:,60].mean().round(4)))
    return pd.DataFrame(rows)
pd.set_option('display.width',200)
print('TRAIN'); print(summ(O_tr,A_tr,range(20)))
print('TARGET'); print(summ(O_tg,A_tg,range(20)))
```