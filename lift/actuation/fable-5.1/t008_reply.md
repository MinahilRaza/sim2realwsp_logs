HYPOTHESIS: the policy's close decision is tuned to the training arm's descent speed and uses velocity-related inputs (joint_vel/joint_acc) as well as height; in the slower target arm the fingers are commanded shut while the grip site is on average ~1 cm higher relative to the cube (mean g2c_z −0.013 vs −0.005), so grasps are on the cube's upper edge (cube hangs 1–5 cm below the eef) and the learned hold height (eef z≈0.86) leaves the cube at or below the 0.84 threshold.

The table confirms the systematic shift: in 16 of 20 target episodes the grip site is higher relative to the cube at close time than in the matched training episode, and the held cube sits lower (eef−cube z 0.5–5.3 cm vs 0–1.8 cm), which is exactly the margin that decides success at z>0.84. To localise the cause inside the network, I will do counterfactual forward passes on the target observations around the close decision: replace individual observation fields (joint_vel, joint_acc, g2c, eef_pos, gripper_qpos) with values from the matched training episode at the same gripper height, and measure how a[7] changes. If swapping in training-like velocities/accelerations flips a[7] from "close" to "open", the policy's grasp timing is velocity-conditioned and a velocity-pathway edit is indicated; if only height fields matter, the fix is to shift the height pathway.

```python
W = current_weights()
def act_batch(obs):
    return policy_act(W, obs)
# baseline: a7 as function of time around close in ep 2, 4 (target) vs train
for i in [2,4,0]:
    print('ep',i)
    for t in range(100,140,4):
        o=tg['obs'][i,t]
        print(' t',t,'g2cz',o[9].round(3),'a7',tg['actions'][i,t,7].round(2),'|jv1,3',o[32].round(3),o[34].round(3),'|ja1,3',o[39].round(2),o[41].round(2), 'grip', o[56].round(3))
# counterfactual field swap at target close time: use train obs at same g2cz height
fields=['cube_pos','cube_quat','gripper_to_cube_pos','joint_pos','joint_pos_cos','joint_pos_sin','joint_vel','joint_acc','eef_pos','eef_quat','eef_quat_site','gripper_qpos','gripper_qvel']
rows=[]
for i in range(20):
    a=tg['actions'][i]; o=tg['obs'][i]
    tc=next((t for t in range(40,499) if a[t,7]>0.5 and a[t+1,7]>0.5), -1)
    # training step with closest g2c vector before its own close
    ot=tr['obs'][i]
    at=tr['actions'][i]
    tct=next((t for t in range(40,499) if at[t,7]>0.5 and at[t+1,7]>0.5), -1)
    cand=range(40,tct+3)
    tt=min(cand, key=lambda t: np.linalg.norm(ot[t,7:10]-o[tc,7:10]))
    base=act_batch(o[tc:tc+1])[0,7]
    r=[tc, tt, base, act_batch(ot[tt:tt+1])[0,7]]
    for f in fields:
        oc=o[tc].copy(); oc[OBS_FIELDS[f]]=ot[tt,OBS_FIELDS[f]]
        r.append(act_batch(oc[None])[0,7])
    rows.append(r)
rows=np.array(rows)
df=pd.DataFrame(rows, columns=['tc','tt','a7_tg','a7_tr_match']+fields)
print(df.round(2).to_string())
print(df.mean().round(2))
```