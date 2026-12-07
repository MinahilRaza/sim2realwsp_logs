HYPOTHESIS: The constant +1 cm x bias and 3 mm white noise on handle_pos perturb the approach (t≈20–40). The arm arrives at the handle along a slightly different path and lands in a pre-existing stall attractor: gripper not opened, a[2] saturated at −1, eef about 4.5 cm short in −y. Once there, the policy holds the stall by itself, whatever the observation error.

The forward pass reproduces recorded actions exactly (3e-8). Removing the 1 cm bias from the inputs at the stall states barely changes the actions (a[2] stays −1, and a[0..6] change by < 0.1). So the stall is a fixed point of the policy at that physical configuration, not something the bias holds in place; the bias/noise matters earlier, in getting there. Next I'll characterise the approach phase across all episodes. For each episode I'll measure the true eef position relative to the true handle at t = 24, 30, 36 and 42, the gripper opening, and whether the episode succeeded. That shows which approach states lead to the stall, so I can then ask what in the policy's inputs pushes the target into them. I'll also quantify how much the actions at approach states change from the bias alone versus the noise alone. I'll do this by replacing the target handle observation with the clean value, which is known pre-contact from the matched training episode.

```python
def clean_obs(o, i):
    """replace handle obs with true pre-contact handle pos (valid while hinge~0 & handle~0)"""
    o2=o.copy(); o2[...,3:6]=true_h[i]; o2[...,10:13]=true_h[i]-o2[...,49:52]; return o2
rows=[]
for i in range(20):
    for name,o,d in [('tr',o_tr,tr),('tg',o_tg,tg)]:
        r=[name,i,int(d['success'][i])]
        for t in [24,30,36,42]:
            te=true_h[i]-o[i,t,49:52]; r+= [*te.round(3), round(o[i,t,60],3)]
        rows.append(r)
cols=['env','ep','succ']+[f'{c}{t}' for t in [24,30,36,42] for c in ['x','y','z','g']]
print(pd.DataFrame(rows,columns=cols).to_string())
```