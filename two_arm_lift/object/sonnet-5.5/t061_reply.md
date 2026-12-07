HYPOTHESIS: The policy has absolute heights built in for the training pot geometry, and the target pot is 1.2x larger, so its handle bar sits 2.8 cm higher above both the table and the pot bottom. This causes two failures. (1) In the approach, its fixed descent drives the fingers onto the higher bar or rim. (2) In the hold, its height regulation keeps the handles at the trained absolute height, so the pot bottom ends 2.8 cm lower, close to the 10 cm success line.

Run 60 found the policy does regulate height while holding: shifting the held scene 2 cm up gives -0.006 to -0.007 commanded z, and 2 cm down gives +0.006 to +0.009. It also showed the hold-height consequence directly in the data:
- Successful target episodes end with the pot bottom at 12.4 cm on average (minimum 10.4 cm), against 15.3 cm (minimum 11.7 cm) in training.
- Over all held steps, the target pot bottom averages 10.1 cm (10th percentile 5.6 cm), against 13.1 cm in training.

So the target hold set point is about 2.8-3 cm too low. That threatens success even after a good grasp, consistent with seeds 1, 5 and 11, which lifted but failed at the end.

Next I'll find which inputs carry the hold height feedback, comparing:
- arm configuration (joint angles plus eef),
- pot and handle heights,
- gripper_to_handle z.

If pot and handle heights carry it, a size-gated perception shift is exactly linear in the inputs (the cue mean(handle z) - pot z is itself linear) and can be written cleanly into W0/b0. If the joint angles carry it, I'll need the joint-shift construction or an output-side offset.

```python
def shift_parts(obs, dz, parts):
    o = obs.copy(); k = dz/0.028
    for r in (0,1):
        b=50*r
        if 'q' in parts:
            q = o[...,19+b:26+b] + DQ[r]*k
            o[...,19+b:26+b]=q; o[...,26+b:33+b]=np.cos(q); o[...,33+b:40+b]=np.sin(q)
        if 'eef' in parts: o[...,56+b]+=dz
    if 'pot' in parts: o[...,2]+=dz
    if 'hdl' in parts: o[...,9]+=dz; o[...,12]+=dz
    if 'g' in parts: o[...,15]-=dz; o[...,18]-=dz     # gripper_to_handle z (handle - eef)
    return o
for parts in [('q','eef','pot','hdl'),('q',),('eef',),('pot',),('hdl',),('pot','hdl'),('g',),('q','eef')]:
    d0_,d1_ = cmd_world(shift_parts(Oh,0.02,parts), Wc)
    print(f'HOLD +2cm via {str(parts):28s}: d cmd z r0 {np.mean(d0_[:,2]-c0[:,2]):+.4f} r1 {np.mean(d1_[:,2]-c1[:,2]):+.4f} | d cmd y r0 {np.mean(d0_[:,1]-c0[:,1]):+.4f} r1 {np.mean(d1_[:,1]-c1[:,1]):+.4f}')
```