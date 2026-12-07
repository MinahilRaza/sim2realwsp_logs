HYPOTHESIS: The target environment's handle_pos sensor carries a constant +1.0 cm bias in world x, the same in every episode, plus white noise of about 3 mm per axis per step. The policy relies on handle_to_eef/handle_pos to place the gripper, so it aims about 1 cm off in x, and the jitter perturbs its approach. Some episodes stall about 4 cm from the handle or grasp late.

The noise model is very clean. Every target episode has the same mean error of about +10.0 mm in x (std across episodes 0.6 mm), about 0 in y and z, and an independent per-step std of about 2.9 mm on every axis (lag-1 autocorrelation ≈ 0). Only handle_pos and the derived handle_to_eef are affected; at t=0 every other field is identical. The bias is along world x for every door rotation, which suggests a sensor or frame offset rather than a handle physically mounted elsewhere on the leaf. I still need to check whether it's purely observational. I'll compute the true handle position (the matched training episode's handle, valid while hinge and handle are at 0) and compare the true eef-to-handle error at grasp time in target versus training. I'll also look at the scene geometry (which world axis points from robot to door). If successful target grasps put the eef at the same true position as in training, the handle physically didn't move and only the reading is wrong. If the eef sits about 1 cm off in x in stalled episodes, the bias is steering it.

```python
# geometry
print('door_pos ep0', o_tr[0,0,0:3].round(3), 'handle', o_tr[0,0,3:6].round(3), 'eef0', o_tr[0,0,49:52].round(3))
true_h = o_tr[:20,0,3:6]  # true handle pos pre-contact (hinge=0, handle=0)
def true_err(i, t):
    return true_h[i] - o_tg[i,t,49:52]
# training: eef relative to handle at the moment handle starts turning (|hq|>0.05)
for name,o,n in [('tr',o_tr,20),('tg',o_tg,20)]:
    rows=[]
    for i in range(n):
        hq=np.abs(o[i,:,13]); 
        # last 'approach' state: step when min distance to TRUE handle before turning
        tt = int(np.argmax(hq>0.05)) if (hq>0.05).any() else 120
        tt = min(tt,120)
        e = true_h[i]-o[i,:tt+1,49:52]; dist=np.linalg.norm(e,axis=1); k=int(np.argmin(dist))
        rows.append(np.r_[i, tt, k, e[k], dist[k], o[i,k,10:13]])
    print(name); print(pd.DataFrame(np.array(rows),columns=['ep','t_turn','k','tex','tey','tez','tdist','obsx','obsy','obsz']).round(4).to_string())
```