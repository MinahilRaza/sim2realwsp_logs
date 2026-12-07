HYPOTHESIS: the target pot body is ~20% larger (rim/handles 2.8 cm higher, 1.4 cm further out); the policy descends open-loop at ~2 mm/step until contact while servoing laterally, so with the bigger pot the fingertips reach the rim level ~14 steps earlier and ~5 cm further inward than in training (inner finger over or inside the wall), hooking on the rim/wall and wedging the arm.

The training traces show the descent never stops on its own: it continues past bar level (to −9/−12 mm) until the fingers sit on the bar, i.e. the vertical motion is a contact-limited open-loop component while the lateral motion is a servo on g2h. So the fix must change the arc so that lateral convergence precedes the descent to rim level. To decide between slowing the descent (output-side: which joints produce it) and speeding up the lateral servo (input-side: g2h-xy gain, or a perceived outward shift), I will decompose the intended Cartesian motion per joint during the approach (which joints carry the descent vs the lateral motion) and check how saturated the lateral-driving actions already are. If the descent is carried by one or two joints that contribute little to lateral motion, a modest output-gain reduction of those joints is a clean lever; if the lateral actions are far from saturation, raising the g2h-xy input gain is viable.

```python
def per_joint_motion(o, a, robot):
    qs = F['robot0_joint_pos'] if robot==0 else F['robot1_joint_pos']
    J = jac(o[qs], robot); dq = 0.05*(a[:7] if robot==0 else a[8:15]); R = handle_frame(o,robot)
    return (R@J)*dq[None,:]   # 3x7: contribution of each joint to inward/along/up
rng=np.random.default_rng(3)
for robot in (0,1):
    C=[]; sat=[]
    for _ in range(150):
        e=rng.integers(0,100); t=rng.integers(5,30)
        C.append(per_joint_motion(O_tr[e,t],A_tr[e,t],robot)); sat.append(np.abs(A_tr[e,t,(0 if robot==0 else 8):(7 if robot==0 else 15)])>0.98)
    C=np.array(C); sat=np.array(sat)
    print(f'robot{robot} approach (t5-30): mean contribution per joint [mm/step]: rows inward/along/up')
    print(np.round(C.mean(0)*1000,1))
    print('   mean |contrib| up:', np.round(np.abs(C[:,2,:]).mean(0)*1000,1), ' frac saturated per joint', np.round(sat.mean(0),2))
    print('   total mean intended (in,along,up):', np.round(C.sum(2).mean(0)*1000,1))
# also Jacobian columns' vertical sensitivity at home pose (how much each joint moves eef up per rad)
o=O_tr[0,0]; J0=handle_frame(o,0)@jac(o[F['robot0_joint_pos']],0); print('robot0 home: dEef/dq (m/rad) rows in/along/up\n', np.round(J0,3))
```