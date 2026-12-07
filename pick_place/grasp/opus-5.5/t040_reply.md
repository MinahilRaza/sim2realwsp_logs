HYPOTHESIS: The target gripper's command ramp is ~3.05x slower. Besides the premature lift (addressed by fix A), the release also suffers: the slow ramp needs ~20 steps of sustained "open" commands before the fingers part, while the policy's release command near the compartment is a short, dithering pattern that the fast training ramp turns into an opening within ~7 steps.

Training released seeds 4 and 17 early along the carry (x ≈ 0.064-0.077 m) and the carton landed at x≈0.02. In the target the sustained release command came only at x≈-0.04 to -0.06 m and the fingers opened at x≈-0.16 to -0.17 m. So the target release is late even before the dead time, possibly because a dithering a7 near the release point does nothing with a slow ramp. To verify, I'll print a7 over the carry for target seeds 4 and 17 and their training twins, from 40 steps before the training release to the target opening, with the carton position. If the target's a7 dithers around zero where training's goes negative and opens, the release mechanism is a sign-integration problem that a gripper-pathway edit could address.

```python
def a7_carry(O,A,e,t0,t1,step=3):
    return [(t, round(A[e,t,7],2), O[e,t,7:9].round(3).tolist(), round(O[e,t,60]-O[e,t,61],4)) for t in range(t0,t1,step)]
for s,(t0,t1) in {4:(150,250),17:(140,225)}.items():
    e=int(np.where(tg_seed==s)[0][0])
    print('seed',s,'TARGET'); 
    for r in a7_carry(O_tg,A_tg,e,t0,t1): print('   ',r)
    print('seed',s,'TRAIN')
    for r in a7_carry(O_tr,A_tr,s,t0-20,t0+40): print('   ',r)
```