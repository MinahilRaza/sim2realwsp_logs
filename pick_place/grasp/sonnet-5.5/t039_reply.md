HYPOTHESIS: The target gripper's command integrator ramps ~3-4x slower (fitted ramp 0.064 per step vs ~0.17 in training, same finger lag α ≈ 0.2-0.26). The policy's close at grasp and open at release are timed for the fast ramp, so the fingers reach the carton too late at grasp and free it ~10 steps late at release.

The integrator model fits the target's first 60 steps very well (gap RMSE 0.85 mm), using only the command sign, the ramp rate and a finger lag. The training fit is poor (4.4 mm) because its fast, chattering gripper is less well described, but the ramp is clearly faster. With a reliable target gripper model I can test the grasp-side anticipation offline. Holding the recorded arm and carton states fixed (the arm depends only weakly on the gripper state), I'll replay the gripper in closed loop over the ~30 steps before each target episode's lift start. At each step the policy sees the modelled gap and finger velocity, and its command drives the model. I'll first check that the unedited replay reproduces the recorded gaps. Then I'll compare the predicted gap at lift start with offsets +0.5 and +1.0 added to the gripper pre-activation. Gaps ≤ ~0.055 at lift start in the failed episodes would make the offset worthwhile; small changes would refute grasp-side anticipation.

```python
r_t, al_t = 0.0639, 0.202
def replay(e_i, t_s, t_e, delta, Wt=None, obs_src=None, act_src=None):
    Wt = W if Wt is None else Wt
    o_src = obs_t if obs_src is None else obs_src
    gap = o_src[e_i,t_s,60]-o_src[e_i,t_s,61]; ca = np.clip(1-gap/0.04,-1,1); prev=gap
    gaps=[gap]; cmds=[]
    for t in range(t_s, t_e):
        ob = o_src[e_i,t].copy(); ob[60]=gap/2; ob[61]=-gap/2; v=(gap-prev)*20/2; ob[62]=v; ob[63]=-v
        p = policy_forward(Wt, ob[None])[5][0,7] + delta
        cmds.append(np.sign(p))
        ca = np.clip(ca + r_t*np.sign(p), -1, 1); tgt=0.04*(1-ca); prev=gap; gap = gap + al_t*(tgt-gap); gaps.append(gap)
    return np.array(gaps), np.array(cmds)
print('seed | lift step | recorded gap@lift | replay d=0 | d=0.5 | d=1.0 | rmse replay vs recorded (d=0)')
for i,s in enumerate(seeds):
    t_al, t_lift = int(wg[i,0]), int(wg[i,1])
    if t_lift<0: continue
    t_s=max(1,t_lift-30)
    rec = obs_t[i,t_s:t_lift+1,60]-obs_t[i,t_s:t_lift+1,61]
    res=[]
    for dl in [0,0.5,1.0]:
        gp,_=replay(i,t_s,t_lift,dl); res.append(gp[-1])
    g0,_=replay(i,t_s,t_lift,0)
    print(s, int(tg['success'][i]), t_lift, round(float(rec[-1]),3), [round(float(x),3) for x in res], round(float(np.sqrt(np.mean((g0-rec)**2))),4), 'grasped' if tg['phase_first_step'][i,1]>=0 else '')
```