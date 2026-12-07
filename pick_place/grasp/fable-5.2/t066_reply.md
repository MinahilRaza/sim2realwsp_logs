HYPOTHESIS: The target gripper actuates about 3.1x slower (integrator step 0.059 instead of 0.183, plus about 2 steps of actuator lag); the policy starts and paces its finger closing for the fast gripper, so at the arm reversal the fingers are still well above carton width and the lifting hand tips the carton, and the release takes about 20 steps instead of 7, so the hand carries the carton 3-7 cm further toward the far edge of the compartment before it drops.

There are 13 very clean phase units: saturated near ±0.97 through the start and approach, and at the opposite sign through hold and late carry, in both training and target rollouts; some stay flipped after release (139, 130, 214, 52, 19, 102, 70, 58, 25) and unit 88 returns. Their current gripper weights are tiny (net contribution -0.15 in approach, +0.16 in carry), so they are available as a phase signal for the approach offset. For the release I would rather not subtract 2.5-3 from a7 through the whole hold, where a7 is about 5 but dips to 3 in some episodes; the offset should switch on during the carry. So I now look for units that change sign between early hold and the last steps before the open command, and measure when they flip relative to the open command and how consistently. Units that flip a consistent 15-30 steps before the open command, in every episode, would give a release-advance signal that only acts when the carry is under way.

```python
rows = []
ep_info = []
for _, r in Rt.iterrows():
    e = int(np.where(D['tr']['seed'] == r.seed)[0][0]); trv = int(ls_all[(True, int(r.seed))]); to = int(r.t_open)
    if to - trv < 25: continue
    ep_info.append((e, trv, to))
print('episodes used:', len(ep_info))
early = np.array([D['tr']['H1'][e, trv+4:trv+10].mean(0) for e, trv, to in ep_info])
late = np.array([D['tr']['H1'][e, to-3:to+1].mean(0) for e, trv, to in ep_info])
appm = np.array([D['tr']['H1'][e, trv-30:trv-3].mean(0) for e, trv, to in ep_info])
postm = np.array([D['tr']['H1'][e, to+15:].mean(0) for e, trv, to in ep_info])
dur = np.array([D['tr']['H1'][e, to+1:to+8].mean(0) for e, trv, to in ep_info])       # while the (fast) fingers let go
cons = ((np.sign(early) != np.sign(late)) & (np.abs(early) > 0.5) & (np.abs(late) > 0.5)).mean(0)
units = np.where(cons > 0.85)[0]
out = []
for u in units:
    ft = []
    for (e, trv, to) in ep_info:
        h = D['tr']['H1'][e, :, u]; s_late = np.sign(h[to-3:to+1].mean())
        t = to
        while t > trv and np.sign(h[t]) == s_late: t -= 1
        ft.append(t + 1 - to)
    ft = np.array(ft)
    out.append(dict(unit=int(u), cons=cons[u], early=early[:, u].mean(), late=late[:, u].mean(), app=appm[:, u].mean(), during_release=dur[:, u].mean(), post=postm[:, u].mean(), w7=w7[u],
                    flip_med=np.median(ft), flip_p10=np.quantile(ft, .1), flip_p90=np.quantile(ft, .9), flip_sd=ft.std(), ramp_contrib=w7[u]*(late[:, u].mean() - early[:, u].mean())))
F = pd.DataFrame(out).sort_values('flip_med')
print('units that change sign between early hold and the open command (flip time in steps relative to the open command):')
print(F.round(2).to_string(index=False))
print('sum of ramp contributions of these units: %.2f (total a7 change early hold -> open cmd: %.2f)' % (F.ramp_contrib.sum(), float(((late - early) @ w7).mean())))
```