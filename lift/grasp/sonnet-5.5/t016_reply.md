HYPOTHESIS: the target cube is heavier, so a marginal grasp loses the cube during or after the lift; the gripper squeeze is already saturated, so the fix must act on the arm's lift (acceleration, height) rather than on grip force.

The reconstruction works: the gripper state starts at -1 (fingers open at 0.04) and the held-phase grip state is at least 0.8 in both environments, so the squeeze is already near maximum and a grip-force explanation is ruled out. The remaining difference is the load: extra vertical load, larger creep, a lower hold height. To see how the cube is lost, I'll trace the target episodes that drop the cube (0, 8, 18, 16, 15) over time: cube z, eef z, gap, and the first step at which the cube leaves the lifted state.

```python
def timeline(e, d, label, steps):
    o = d['obs'][e]
    print(f'--- {label} ep{e}: t | cube z | eef z | g2c(x,y,z) | gap(56-57) | lifted')
    for t in steps:
        print(t, o[t,2].round(3), o[t,47].round(3), o[t,7:10].round(3), (o[t,56]-o[t,57]).round(4), int(d['is_success'][e,t]))
for e in [0,18]:
    timeline(e, tg, 'target', list(range(100,200,10))+[250,300,400,499])
    timeline(e, tr, 'train ', list(range(100,200,10))+[250,300,400,499])
```