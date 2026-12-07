HYPOTHESIS: the target pot is ~20% larger (centre 1.4 cm higher, handles 2.8 cm higher and 1.4 cm further out), so the handles sit outside the handle-position range the policy was trained on and its reach/grasp motion—anchored to the training handle height—misses the handles, mostly for robot0.

The step-0 differences are exactly those of a pot body scaled by 1.2 (half-height 7→8.4 cm, handle height 13→15.8 cm above the table, handle separation 31→33.8 cm); the handles are therefore 2.8 cm higher and 1.4 cm closer to each robot, and probably the pot is also heavier if density was kept. Now I need to see how the reach fails: I will plot/print the gripper-to-handle vector components over time in target vs train for matched seeds, checking whether the grippers converge to the old handle height (a z error of ~2.8 cm persisting) or miss in y, and whether the gripper closes at the right time. If the eef in target converges to within a few cm of the handle but with a persistent vertical offset, the fix should be in how the policy reads the handle height/position.

```python
def summarize(k):
    s = seeds_tg[k]
    print(f'--- seed {s}: train succ {tr["success"][s]}, target succ {tg["success"][k]}; phase first (tr/tg):', tr['phase_first_step'][s], tg['phase_first_step'][k])
    for t in [0,10,20,30,40,50,60,80,100,150,200,300,499]:
        g0tr, g0tg = O_tr[s,t,13:16], O_tg[k,t,13:16]
        g1tr, g1tg = O_tr[s,t,16:19], O_tg[k,t,16:19]
        print(f't={t:3d} g0->h0 tr {np.round(g0tr,3)} tg {np.round(g0tg,3)} | g1->h1 tr {np.round(g1tr,3)} tg {np.round(g1tg,3)} | grip tr {A_tr[s,t,7]:+.2f},{A_tr[s,t,15]:+.2f} tg {A_tg[k,t,7]:+.2f},{A_tg[k,t,15]:+.2f} potz tr {O_tr[s,t,2]:.3f} tg {O_tg[k,t,2]:.3f}')
summarize(0)
summarize(9)
```