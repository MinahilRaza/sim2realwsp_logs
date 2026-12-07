HYPOTHESIS: the pot-position sensor fault (+9.8 mm x bias, about 3 mm noise) shifts the policy's targets for the handles. The constant bias causes systematic action changes (|Δa| up to about 0.08 in some joints), which in closed loop move robot0's gripper about 1 cm off the real handle and prevent a stable grasp. The noise adds smaller jitter.

The open-loop sensitivity is modest per step: the bias shifts actions by 0.02 to 0.08 and the noise by 0.01 to 0.035. So the failure must come from closed-loop accumulation or from a sensitive decision, not from a large instantaneous effect. I will compare the failed target episodes with their matched training episodes over time, for seeds 5, 7, 37 and 43 (no grasp0). I will track the observed gripper0-to-handle0 vector, the bias-corrected "true" estimate (obs minus bias), robot0's gripper command a[7] and finger qpos, and the eef position. This shows where robot0's hand ends up relative to the real handle, and whether the gripper closes on nothing, never closes, or closes and slips.

```python
def ts(k, s, steps):
    g_tg = f(O_tg[k],'gripper0_to_handle0'); g_tr = f(O_tr[s],'gripper0_to_handle0')
    print(f'--- seed {s}: step | train g2h0(mm) a7 fq | target obs g2h0-bias(mm) a7 fq grasp0')
    for t in steps:
        print(t, np.round(g_tr[t]*1000,0), round(float(tr['actions'][s,t,7]),2), np.round(f(O_tr[s,t],'robot0_gripper_qpos')*1000,1), '|',
              np.round((g_tg[t]-bias_vec)*1000,0), round(float(tg['actions'][k,t,7]),2), np.round(f(O_tg[k,t],'robot0_gripper_qpos')*1000,1), int(tg['phases'][k,t,2]))
for k in [5, 18]:
    ts(k, seeds[k], list(range(0,80,6))+[100,150,200,300,450])
```