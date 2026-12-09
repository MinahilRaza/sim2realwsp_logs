HYPOTHESIS: In the target environment the policy enters a ~4–5 Hz limit cycle near the goal, dominated by the wrist-roll (wr1) action. It is most likely sustained by the different real actuation path (10 Hz sample-and-hold SDK trajectories with ~0.04–0.06 s dead time, instead of the 500 Hz reference tracked by a stiff PD), so the policy's fast feedback on velocity/error, especially through wr1, becomes unstable.

The observation comparison found no static input offset that could explain the failure. Base signals are quieter on the robot than in training. Body pitch differs by +0.008 rad and f1x by −0.01 rad, both small. The large differences in joint velocities (wr1 qd std 1.05 vs 0.19 rad/s near the goal; tip_vel std ~0.1–0.25 vs ~0.03 m/s) are what the oscillation itself produces. Next I will print the whole command chain for wr1 (and el0) over ~1 s of the hold phase in one target rollout: action → desired → filtered goal → reference → sent command → measured q and qd. I will put the same chain from a training rollout next to it. This shows the phase relation between action and measured motion, and whether the sample-and-hold sending creates steps that the policy reacts to. If measured qd lags the action by ~half a period (~0.1 s) in the target but much less in training, the loop-delay explanation is confirmed.

```python
k=1; dfk=logs[k]
cols=['raw_5','policy_arm_des[5]','arm_ref_goal[5]','arm_ref_q[5]','arm_ref_v[5]','sent_arm[5]','arm_q[5]','arm_qd[5]','dist_tip_goal']
sub=dfk[cols].iloc[150:200].copy()
sub.insert(0,'tms',(dfk['loop_t'].iloc[150:200]-dfk['loop_t'].iloc[150])*1000)
sub.insert(1,'new_send',np.r_[0,np.diff(dfk['sent_arm_t'].values)][150:200]!=0)
pd.set_option('display.width',250)
print(sub.round(3).to_string())
e=1; L=400
print(pd.DataFrame(np.c_[tr['actions'][e,150:180,5], tr['filtered_goal'][e,150:180,5], tr['reference_goal'][e,150:180,5], tr['reference_q'][e,150:180,5], tr['reference_qd'][e,150:180,5], tr['arm_q'][e,150:180,5], tr['arm_qd'][e,150:180,5]], columns=['a5','filt','refgoal','refq','refqd','q','qd']).round(3).to_string())
```