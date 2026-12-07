HYPOTHESIS: The target gripper's command ramp is about 3x slower. Slowly closing fingers read as "stopped", so the policy lifts before the grasp is complete. Opening takes about 20 steps instead of 7. The two dropped cartons (seeds 4 and 17) come from disturbed grasps/carries, not from the release dead time itself.

Run 43 narrows the late-release trigger to one input: the velocity of joint 1, the shoulder. Swapping only that value flips a7 to -0.59 (seed 4) and -0.25 (seed 17). In both episodes the arm is still rising during carry, with dz of +1 to +3 mm/step and slow y motion of 2.5-5 mm/step. Training release onsets have dz of about -0.9 and dy of about +8.9 mm/step. So the policy reasonably holds the carton while the arm is still lifting, and these drops follow from an abnormal lift rather than a separate release defect. The other six target releases look normal: they land around x≈-0.035, about as far from the compartment centre as training landings (x≈+0.035).

Next I will trace the full grasp-to-release sequence for seeds 4 and 17 in both environments, to see why the target lift is prolonged. I will also check whether Fix A changes the vertical command in those states. If the target grasp there was made with the grip site near the carton centre (late or partial finger closure) and Fix A moves the lift decision toward the training pattern, that supports treating these two failures as part of the grasp-timing cause.

```python
def trace(d, e, t0, t1, step=2, W=Wo):
    o = d['obs'][e]; a = d['actions'][e]; ph = d['phases'][e]
    aW = acts(W, o[t0:t1])
    v = eefvel(o)*1000
    rows=[]
    for t in range(t0,t1,step):
        w = o[t,60]-o[t,61]
        rows.append((t, round(float(o[t,51]),3), round(float(o[t,9]),3), round(float(w),4), round(float((o[t,62]-o[t,63])),4),
                     round(float(a[t,7]),2), np.round(v[min(t+1,499)],1).tolist(), ''.join('1' if x else '0' for x in ph[t]), round(float(aW[t-t0,7]),2)))
    return rows
for s in [4,17]:
    e = int(np.where(seeds_tg==s)[0][0])
    print('seed',s,'phase_first tg',tg['phase_first_step'][e],'tr',tr['phase_first_step'][s])
    gt = tg['phase_first_step'][e][1]; gr = tr['phase_first_step'][s][1]
    print(' TG (t, eefz, milkz, width, wvel, a7, next eefvel mm, phases, a7_current)')
    for r in trace(tg,e,max(gt-20,0),gt+60,3, Wc): print('  ',r)
    print(' TR')
    for r in trace(tr,s,max(gr-20,0),gr+50,3, Wc): print('  ',r)
```