HYPOTHESIS: the target gripper's position target ramps ~3x more slowly, delaying finger closure and (via wind-up while the fingers are blocked) delaying release ~2-3x, while the policy's arm timing is configuration-driven, so grasps are missed/toppled and releases overshoot the compartment.

The recorded data confirm the side effect: joints 0, 2, 4, 6 are held by a symmetric ±1 dither in 60–65% of windows, and after output scaling their clipped actions no longer cancel (mean scaled action 0.07–0.32, i.e. a creep of up to 60% of the dilated full speed), while joints 1, 3, 5 are unaffected (0.014) and all moving windows keep their sign. Before deciding how to handle the roll joints, I need to know (a) in which phases their holds occur (a creep during the ~380-step hover after placing could push the carton), and (b) whether the policy has an intrinsic velocity-damping response (∂pre/∂v < 0) that could slow the arm through amplified velocity perception instead of output scaling.

```python
# (a) hold windows of roll joints by phase
ph_w = tr['phases'][:, :n].reshape(100,-1,win,6)
lift_w = ph_w[:,:,:,2].any(axis=2); grasp_w = ph_w[:,:,:,1].any(axis=2); placed_w = ph_w[:,:,:,4].any(axis=2)
phase_w = np.where(placed_w, 3, np.where(lift_w, 2, np.where(grasp_w, 1, 0)))
names = ['approach','grasped_low','lift/carry','after_place']
for j in [0,2,4,6]:
    print(f'joint {j}:')
    for p in range(4):
        m = (phase_w==p)
        h = hold[:,:,j] & m
        d = np.abs(ms[:,:,j][h])
        print(f'    {names[p]:12s} windows {m.sum():5d}, hold frac {h.sum()/max(m.sum(),1):.2f}, |mean scaled| median {np.median(d) if len(d) else 0:.3f} 90pct {np.percentile(d,90) if len(d) else 0:.3f}')
# (b) velocity gain of the original network: d pre_j / d v_j via finite difference on recorded states
sub = obs_f[::20]
_,_,_,_,_,o_base = policy_forward(W, sub)
gains=[]
for j in range(7):
    o2 = sub.copy(); o2[:,35+j] += 0.05
    _,_,_,_,_,o_p = policy_forward(W, o2)
    g = (o_p[:,j]-o_base[:,j])/0.05
    gains.append((np.median(g), np.percentile(g,10), np.percentile(g,90), (g<0).mean()))
print('d pre_j/d v_j (per rad/s): median, 10pct, 90pct, frac negative')
for j,g in enumerate(gains): print(j, np.round(g,2))
```