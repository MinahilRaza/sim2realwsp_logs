HYPOTHESIS: Robot0's gripper is slower/weaker in the target (its fingers move at roughly half the training speed for the same command), so robot0 closes late and holds the handle less firmly; the pot then slips out of robot0's hand during the lift/hold, while robot1's gripper is unchanged.

Robot0's finger opening speed is about half the training value (step 5: 0.0263 vs 0.0335 m from 0.0208 start), while robot1's is identical, confirming the change is robot0's gripper actuation. To see how this produces failures, I now look at the failed target episodes over the whole episode: pot height, both grasp flags, robot0 finger position and its gripper command — to check whether the pot is dropped by robot0 (grasp0 lost while grasp1 holds), and when. If the hypothesis is right, failures should show grasp0 switching off during the hold while robot1 still holds the handle, with the pot tilting and falling.

```python
ph_tg = tg['phases']; ph_tr = tr['phases']
def summary(obs, acts, ph, label):
    potz = fld(obs,'pot_pos')[:,2]
    g0q = fld(obs,'robot0_gripper_qpos')[:,0]
    g1q = fld(obs,'robot1_gripper_qpos')[:,0]
    print(label)
    print(' step potz   g0 g1 lift succ  g0q    g1q    a0grip a1grip  d0     d1')
    for t in list(range(0,120,10))+list(range(120,500,40))+[499]:
        d0 = np.linalg.norm(fld(obs,'gripper0_to_handle0')[t]); d1 = np.linalg.norm(fld(obs,'gripper1_to_handle1')[t])
        print(f"{t:4d} {potz[t]:.3f}  {int(ph[t,2])}  {int(ph[t,3])}  {int(ph[t,4])}    {int(ph[t,5])}   {g0q[t]:.4f} {g1q[t]:.4f}  {acts[t,7]:6.2f} {acts[t,15]:6.2f}  {d0:.3f}  {d1:.3f}")
for s in [73, 79, 56]:
    j = list(seeds_tg).index(s)
    summary(tg['obs'][j], tg['actions'][j], ph_tg[j], f'TARGET seed {s}')
    summary(tr['obs'][s], tr['actions'][s], ph_tr[s], f'TRAIN seed {s}')
```