HYPOTHESIS: Robot0's joint controller is underdamped in the target (kp = 50, ζ ≈ 0.5). The main reach failure comes from joint 1's saturated command (mean pre-clip z = 3.0) during the approach. That command is spread across many hidden units, not a few: the top 20 layer-1 units supply only 1.4 of its 3.0 reach-specific drive.

Because the drive is distributed, there is no small set of "reach units" to rescale. Any fix for joint 1 has to act on the whole row or on its interaction with velocity. Before choosing how, I need to know whether underdamping also causes failures after the grasp. Target episode 18 reached success at step 55 and episode 15 at step 98, yet both failed at the end. If they drop the pot during the lift or hold through robot0 oscillation, the fix must also add damping there. In those phases joints 2 and 3 carry the load at or near saturation, which again limits an output-side correction. I'll print their timelines from the lift onward, together with robot0's speed, the pot height and tilt, and grasp flags. Ringing robot0 joints before the drop would confirm the hold-phase role; a slow slip without oscillation would not.

```python
def timeline2(d,e,steps):
    o=d['obs'][e]; ph=d['phases'][e]; a=d['actions'][e]
    rows=[]
    for t in steps:
        rows.append(dict(t=t, potz=round(o[t,2]-0.80,3), tilt=round(tilt(o[t,3:7]),1), d0=round(np.linalg.norm(o[t,13:16]),3), d1=round(np.linalg.norm(o[t,16:19]),3),
            g0q=round(o[t,65]-o[t,66],3), g1q=round(o[t,115]-o[t,116],3), sp0=round(np.linalg.norm(o[t,40:47]),3), sp1=round(np.linalg.norm(o[t,90:97]),3),
            a7=round(a[t,7],2), a15=round(a[t,15],2), ph=''.join('1' if p else '.' for p in ph[t])))
    return pd.DataFrame(rows)
print('TARGET 18'); print(timeline2(tg,18,range(30,500,20)).to_string())
print('TARGET 15'); print(timeline2(tg,15,range(30,500,25)).to_string())
```