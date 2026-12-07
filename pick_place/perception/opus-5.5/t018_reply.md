HYPOTHESIS: The target corrupts the carton-position sensor with a constant world-frame bias b = (0.015, 0.015, 0) m plus about 3 mm white noise. The policy is hurt mainly through milk_to_eef_pos, which carries R(q)^T·b. An orientation-aware first-layer correction (Fix B) removes almost all of the bias-induced action error.

On bias-corrupted training observations, Fix B cuts the mean action error from 0.095 to 0.004 (arm, pre-grasp) and from 0.070 to 0.004 (gripper). With noise added, the error is 0.018/0.021, the noise floor. The constant correction (Fix A) leaves 0.021/0.030 from bias alone. Both cost about 0.09 in the clean training environment, as expected: they make the policy perceive a −2 cm shift there. Before going further I want to confirm the failure mechanism directly. In target episodes, when the policy first commands the gripper to close, the hand should be displaced from the true carton by about +1.5 cm in x and y relative to the same moment in the matched training episode. I will also check how saturated the gripper and arm pre-clip outputs are, to judge whether about 0.02 of noise-induced action jitter could flip a decision.

```python
def first_close(A):
    f=np.where(A[:,7]>0)[0]; return f[0] if len(f) else -1
rows=[]
for e in range(20):
    s=seeds[e]
    t1=first_close(tr['actions'][s]); t2=first_close(tga[e])
    mt = tr['obs'][s,max(t1,0),7:10]  # true carton (static before grasp)
    p = true_pos[e]
    r1 = tr['obs'][s,t1,49:52]-tr['obs'][s,t1,7:10] if t1>=0 else np.full(3,np.nan)
    r2 = tgo[e,t2,49:52]-p if t2>=0 else np.full(3,np.nan)
    rows.append([s, tg['success'][e], t1, t2, *r1.round(3), *r2.round(3), *(r2-r1).round(3)])
print(pd.DataFrame(rows, columns=['seed','tg_succ','tr_close','tg_close','tr_dx','tr_dy','tr_dz','tg_dx','tg_dy','tg_dz','ddx','ddy','ddz']).to_string())
_,_,_,_,_,out = policy_forward(Wbase, Otr.reshape(-1,64))
out=np.asarray(out)
print('pre-clip gripper |out| percentiles', np.percentile(np.abs(out[:,7]),[5,25,50,75]).round(3))
print('pre-clip arm |out| percentiles', np.percentile(np.abs(out[:,:7]),[5,25,50,75]).round(3))
```