HYPOTHESIS: The pot body is 1.2× larger so the handle loop/rim is 2.8 cm higher; the policy's approach lands the fingertips on the loop/rim while still inboard, and its continued saturated downward push creates friction that stops the outward slide, so the hand never reaches the bar.

The eef frame is rotated ~45° to the handle axes at grasp, and the grasp positions (grip site up to 4–5 cm to the +side and 2–4 cm inboard of the handle site) show the policy drifts sideways until the loop's side bar or corner sits between the fingers — so the side drift is purposeful, and the structure the fingers can slide over includes an open loop interior. A float that slides outward from a rim stall may let the hand drop into that opening (both fingers unsupported), where it would sink and the gripper would close on nothing; the signature of that trapped state is a fully closed gripper (qpos → 0, impossible on a 2 cm bar: grasp qpos ≥ 0.0135) while stationary and the pot on the table. Before adding an "unstick" gate for it, I check the data: the minimum finger qpos ever seen in training (grasped/hold states) and in the target rollouts, and whether any recorded target state already shows this trapped signature.

```python
print('train min finger qpos (col65) overall %.4f, in hold&grasped states %.4f'%(o_tr[:,:,65].min(), np.min(hold_q)))
print('train min finger qpos col115 %.4f'%o_tr[:,:,115].min())
for name,o,col in [('target arm0',o_tg,65),('target arm1',o_tg,115)]:
    low=(o[:,:,col]<0.008)
    print(name,'states with qpos<0.008:', int(low.sum()), 'episodes:', [ (int(seeds_tg[i]), int(low[i].sum()), int(np.argmax(low[i]))) for i in range(20) if low[i].any()])
# in those target states, where is the hand? (out, side, up)
for i in range(20):
    for which,col in [(0,65),(1,115)]:
        ts_=np.where(o_tg[i,:,col]<0.008)[0]
        if len(ts_)>0:
            t=ts_[0]; rf=to_frame(o_tg,i,t,which,relw(o_tg,i,t,which))*1000
            print(f'  seed {seeds_tg[i]} arm{which} first closed at t={t}: rel (out,side,up) mm {rf.round(0)}; qpos min {o_tg[i,:,col].min():.4f}; later grasp? {int(tg["phase_first_step"][i,2 if which==0 else 3])}')
```