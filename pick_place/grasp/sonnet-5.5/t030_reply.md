HYPOTHESIS: The target gripper is slower and lagged: it moves ~0.002 m/step of gap only after two consecutive same-sign commands, and every sign reversal costs about a step of near-zero motion. The policy's high-gain, flickering gripper regulator (sign changes on 48-70% of steps) and its arm-timed lift, both tuned for a fast gripper, leave the fingers too wide when the lift starts.

The target gripper model is clear.
- Two consecutive close commands give -0.0019 m/step and two opens +0.0017 m/step.
- A command reversal gives ~0 motion for that step, and the next step's motion follows the previous step's (AR coefficient 0.86-0.93).

So in the target every flicker of the gripper command costs closing progress, while in training the fast gripper hides it. Before deciding between "close earlier" and "stop chattering", I'll look at the actual command sequences and gaps over the 25 steps before the first lift attempt in several target failures (seeds 0, 3, 10, 14, 21, 22) and their matched training episodes. Frequent open commands while the target hand is at the carton would mean chattering is a major cause of the missing closure. If instead the command is steadily "close" for many steps and the gap is still wide at lift, the main cause is timing.

```python
def seqs(s, t0, t1):
    i=seeds.index(s)
    at=''.join('+' if x>0 else '-' for x in act_t[i,t0:t1,7]); ar=''.join('+' if x>0 else '-' for x in tr['actions'][s,t0:t1,7])
    gt=obs_t[i,t0:t1,60]-obs_t[i,t0:t1,61]; gr=tr['obs'][s,t0:t1,60]-tr['obs'][s,t0:t1,61]
    dt=np.linalg.norm(obs_t[i,t0:t1,49:52]-obs_t[i,t0:t1,7:10],axis=1); dr=np.linalg.norm(tr['obs'][s,t0:t1,49:52]-tr['obs'][s,t0:t1,7:10],axis=1)
    print(f'seed {s} steps {t0}-{t1}\n  TGT a7 {at}\n  TGT gap', np.round(gt[::3],3), 'd', np.round(dt[::3],3), '\n  TRN a7 {}'.format(ar), '\n  TRN gap', np.round(gr[::3],3), 'd', np.round(dr[::3],3))
for s,t0 in [(0,55),(3,120),(10,40),(14,70),(21,115),(22,60)]:
    seqs(s,t0,t0+30)
```