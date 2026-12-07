HYPOTHESIS: the target arm responds with about half the immediate gain and more velocity persistence (fitted v_{t+1}=0.85v_t+0.017·cmd vs 0.78v_t+0.033·cmd), i.e. a lower-gain/more sluggish joint controller, so the approach is ~40% slower and the grasp/lift phase is disturbed.

The response fit confirms a dynamics change: the immediate gain β halves and the velocity decay α rises for the main joints, matching a lower kp (with proportionally lower kd) or a shorter effective control step. Joints 1 and 3 are already saturated (|a|>0.95 in 90%/65% of approach steps), so simply amplifying arm outputs cannot restore approach speed much; the real question is why episodes fail. I now inspect the four failing target episodes (1, 2, 4, 15) around grasp time: eef–cube distance, cube z, finger positions, gripper command and arm commands, to see whether the cube slips, the gripper reopens, or the arm overshoots. The failure mode will tell which part of the policy's computation (gripper decision vs. arm motion) needs to be changed.

```python
np.set_printoptions(linewidth=200)
def show(d, i, ts, label):
    print('----', label, 'ep', i)
    for t in ts:
        o=d['obs'][i,t]; a=d['actions'][i,t]
        print(t, 'd2c', np.round(np.linalg.norm(o[7:10]),3), 'g2c', o[7:10].round(3), 'cz', o[2].round(3), 'eefz', o[47].round(3),
              'grip', o[56:58].round(3), 'a7', a[7].round(2), 'a1,3', a[[1,3]].round(2), 'r', d['rewards'][i,t].round(2))
show(tg, 2, list(range(120,200,5))+[250,300,400,499], 'target')
show(tg, 4, list(range(100,220,8))+[300,400,499], 'target')
```