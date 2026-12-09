HYPOTHESIS: Two mechanisms. (1) The robot's near-goal 4–5 Hz oscillation comes from the policy's velocity read-outs having too much high-frequency loop gain for the robot's command path; edit A addresses this. (2) A smaller, environment-independent part of the hold offset arises because about 20% of the policy's error correction was delegated to body motion learned with a free body. That motion never happens with the body held fixed.

The goal-shift test quantifies the body's share. For a 1 cm goal shift at training hold states, the arm's commanded fingertip moves 0.58–0.66 cm in one step, and the commanded body change would have moved the fingertip a further 0.14–0.19 cm in PPO training. That is a body share of 0.18–0.23 per axis. At the robot's states it is 0–0.18, because many body outputs are clipped there. For the arm to deliver the whole intended correction, its error response would have to rise by about 1/(1 − 0.2) ≈ 1.25. The scan showed ×1.3 shrinks the commanded offset by ≈0.3 cm without hurting loop margins. That is a modest, physically motivated gain, but it also changes the approach, where err5 is large (up to 5). Next I will test A + err5 ×1.25 against A alone on the approach: the commanded-tip shift along the goal direction (overshoot risk) and the fraction of steps with newly clipped arm actions. I will also check the hold offset change in training and robot states. If the approach shift stays below ~1 cm on average, without new saturation, the secondary edit is low-risk.

```python
def clip_frac(Wd, D, es):
    n=0; c=0
    for e in es:
        L=int(D['length'][e]); o=D['obs'][e,:L]; d,v=dist_speed(D,e); sel=d>0.06
        a=policy_forward(Wd,o[sel])[-1][:,:6]; n+=a.size; c+=(np.abs(a)>1).sum()
    return c/max(n,1)
WB={k:v.copy() for k,v in Wc.items()}; WB['W0'][:,ERR_COLS]*=1.25
for name,Wd in [('A',Wc),('A+err1.25',WB)]:
    approach_effect(Wd,tr,range(100),f'{name} TRAIN'); approach_effect(Wd,tg,range(20),f'{name} TARGET')
    print(f'   clipped arm action frac (d>0.06): TRAIN {clip_frac(Wd,tr,range(100)):.3f} TARGET {clip_frac(Wd,tg,range(20)):.3f}  (orig TRAIN {clip_frac(W_orig,tr,range(100)):.3f})')
    print(f'   hold commanded tip-goal (cm): TRAIN {cmd_dist_with_body(Wd,tr,succ).mean()*100:.2f}; robot goals 1-3: ' + ' '.join(f"{cmd_dist_with_body(Wd,tg,[e for e in range(20) if tg['goal_id'][e]==g],None,rows='last').mean()*100:.2f}" for g in [1,2,3]))
```