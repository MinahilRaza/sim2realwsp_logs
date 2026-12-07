HYPOTHESIS: the target pot is ~20% larger (rim/handles 2.8 cm higher, 1.4 cm further out); the policy's descent is an open-loop, saturated shoulder swing that ends only when the gripper is laterally over the handle / in contact, so with the raised rim the fingertips reach the rim while the gripper is still over the pot wall, hook on it, and the arm wedges.

The perceived-q2 shift barely changes the approach (the shoulder action is saturated, so a small perceived shift cannot slow or stop the swing), which refutes "the swing end point is set by the perceived shoulder angle". I now need to find what actually ends the swing in training: I will plot the shoulder action a[1]/a[9] over time against lateral offset, height, and finger/contact state in training episodes, and compute the sensitivity of a[1] (pre-clip) near the time it leaves saturation. If the swing stops when the lateral g2h offset becomes small (the policy descends until laterally aligned, then contact stops it), then a candidate fix is to make the policy stop/slow the swing earlier via the pre-clip margin on that output; if it stops because of contact-induced velocity changes, the fix must act elsewhere.

```python
Wd = {n: load(n) for n in NAMES}
def pre_out(obs):
    x,pre0,h0,pre1,h1,out = policy_forward(Wd, obs); return out
for e in [0,3,9,12]:
    out = pre_out(O_tr[e])
    R0 = rel_traj(O_tr,e,0)
    print(f'--- train ep {e}: t, a1 preclip, rel0 (in,along,up) mm, g2h norm xy, q2, qd2, finger, grip a')
    for t in range(0,64,4):
        print(f't={t:2d} out1 {out[t,1]:+6.2f} out9 {out[t,9]:+6.2f} rel0 {np.round(R0[t]*1000,0)} |xy| {np.linalg.norm(R0[t,:2])*1000:4.0f} q2 {O_tr[e,t,20]:+.2f} qd2 {O_tr[e,t,41]:+.2f} grip {A_tr[e,t,7]:+.2f}')
```