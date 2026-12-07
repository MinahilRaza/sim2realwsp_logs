HYPOTHESIS: The target environment executes the entire 8-dimensional action vector 2 control steps (100 ms) late (an action delay; observations are fresh), so the purely reactive policy acts on stale state, and its feedback loops for reaching, grasping and holding become sluggish and oscillatory, with lower lift heights and dropped cubes.

The gripper switch events confirm the same 2-step delay on a[7]: in training the finger opening starts changing in the first step after a close command (g[t+1] - g[t] = -2.03e-3), while in the target it stays at 0 for two steps and changes only between t+2 and t+3. Target episodes also show repeated open/close cycles around the grasp (episode 0: close 106, open 107, close 115, open 117, close 123, open 130), which the delay would cause when the policy reacts to finger states that its own pending commands are about to change. Before choosing a fix I want to know where the failures actually happen. I'll compare the phases (approach, grasp, lift, hold) for the failed episodes and quantify oscillation: joint-velocity power during the hold phase, a[7] chatter rate, and cube-z trajectories. I'll also write notes. If the hold phase shows larger oscillations or sign alternation in the target, the delay has destabilised the policy's feedback loops, and anticipation (predicting the state 2 steps ahead) or damping are the natural fixes.

```python
notes = """# Notes
## Findings
- Train env: 91/100 success (first 20: 19/20). Target: 16/20 (fail eps 1,2,4,15). Target successes have lower return (~382 vs ~414), reach ~118 vs ~84 steps, lift ~142 vs ~102, max cube z ~0.855 vs ~0.867.
- Lag regression (run 5,6): joint dq[t] responds to a[t] in train (2.5e-3/unit) but to a[t-2] in target (L0,L1~0, L2~1.3e-3, L4~-0.8e-3) for all 7 joints. => 2-step ACTION DELAY.
- Reward/is_success timing (run 7): reward[t] matches obs[t+1] exactly in both envs -> observations are fresh, it's an action delay not obs delay.
- Gripper (run 8): finger response to a7 also delayed by 2 steps in target.
"""
open('/work/notes.md','w').write(notes)

def phase_stats(d, e):
    o=d['obs'][e]; a=d['actions'][e]; z=o[:,2]
    tl = np.argmax(z>0.84) if (z>0.84).any() else 250
    hold = slice(tl+20, 500)
    qv = o[hold, 31:38]
    chatter = (np.sign(a[hold,7][1:])!=np.sign(a[hold,7][:-1])).mean()
    return dict(t_lift=tl, qv_rms=np.sqrt((qv**2).mean()).round(4), a_rms=np.sqrt((a[hold,:7]**2).mean()).round(3),
                a7_mean=a[hold,7].mean().round(2), chatter=round(chatter,3), z_mean=z[hold].mean().round(4), z_std=z[hold].std().round(4),
                eefz=o[hold,47].mean().round(4), grip=(o[hold,56]-o[hold,57]).mean().round(4))
rows=[]
for e in range(20):
    rows.append(dict(env='tr',ep=e,**phase_stats(tr,e)))
    rows.append(dict(env='tg',ep=e,**phase_stats(tg,e)))
print(pd.DataFrame(rows).to_string())
```