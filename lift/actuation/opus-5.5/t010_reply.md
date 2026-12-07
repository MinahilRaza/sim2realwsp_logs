HYPOTHESIS: A 2-step (100 ms) delay on all actions makes the reactive policy act on stale state: closing commands land when the arm has already moved further, so grasps end up off-centre (cube held 1-2.5 cm lower relative to the grip site), and the hold phase becomes more jittery, leading to slips, near-threshold holds and missed grasps.

The phase table shows the effect of the delay. During hold, joint-velocity RMS is higher in the target (about 0.04-0.047 vs 0.031-0.035), and the cube sits lower relative to the gripper (for example episode 3: cube z minus eef z is -0.018 vs -0.003; episode 2: -0.025 vs -0.012), meaning the grasp is placed badly or the cube slips. The failure modes are near-threshold holds (episode 2: z = 0.836), late drops (episode 1), a grasp that closes on nothing (episode 15: finger opening 0.004, fingers fully closed), and a failed grasp with no recovery (episode 4). All of these fit acting on state that is 100 ms stale. The cause-level fix is anticipation: let the first layer read a prediction of the observation 2 steps ahead, built from the velocity information already in the observation. Before designing it, I need to know which inputs drive the actions (by finite-difference sensitivity of the outputs to each input group on recorded target states) and how far the joints actually move over 2 steps in the target relative to their velocity.

```python
Worig = {n: load_original(n) for n in NAMES}
print(NORM.keys() if hasattr(NORM,'keys') else NORM)
obs_tg = tg['obs'].reshape(-1,60); obs_tr = tr['obs'].reshape(-1,60)
_,_,_,_,_,out0 = policy_forward(Worig, obs_tg[:2000])
# sensitivity: per input field, change in output when perturbing that field by 1 std of its data-variation (in raw units, target data)
std_raw = obs_tr.std(0)
sens = {}
base = policy_forward(Worig, obs_tg)[5]
for name, sl in OBS_FIELDS.items():
    o2 = obs_tg.copy()
    o2[:, sl] += std_raw[sl]*0.5
    d = policy_forward(Worig, o2)[5] - base
    sens[name] = np.abs(d).mean(0).round(3)
print(pd.DataFrame(sens, index=[f'a{i}' for i in range(8)]).T.to_string())
# 2-step joint displacement vs velocity in target
for name,d in [('train',tr),('target',tg)]:
    o=d['obs']; q=o[:,:,10:17]; v=o[:,:,31:38]
    d2=(q[:,2:]-q[:,:-2]).reshape(-1,7); vv=v[:,:-2].reshape(-1,7)
    sl = [(d2[:,j]@vv[:,j])/(vv[:,j]@vv[:,j]) for j in range(7)]
    r2 = [1-((d2[:,j]-sl[j]*vv[:,j])**2).sum()/((d2[:,j]-d2[:,j].mean())**2).sum() for j in range(7)]
    print(name,'slope dq2/qdot (s)', np.round(sl,3), 'r2', np.round(r2,3))
print('q range (train data) min', obs_tr[:,10:17].min(0).round(2), 'max', obs_tr[:,10:17].max(0).round(2))
```