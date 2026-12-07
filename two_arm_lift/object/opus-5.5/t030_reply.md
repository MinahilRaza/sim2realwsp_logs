HYPOTHESIS: The target pot's body is larger (rim/handles +2.8 cm higher, handles 1.4 cm further out; mass ~unchanged). The approach descent comes from the shoulder (joint 1) being driven into saturation, and that drive decays only as the approach progresses by some state signal that does not register the taller pot, so the fingertips reach rim height too early and jam. The lift also stops at about the training absolute handle height, leaving the bottom marginal.

In training the shoulder pre-activation falls from ~3.5 (step 10) to 1.3 (step 30) and ≈0 (step 40). The network does have a progress signal that switches the descent off, and it crosses the clip near step 33. In target the decay is similar, slightly earlier. To find the channel that carries this signal, I'll decompose the drop of the joint-1 pre-activation between step 10 and step 35 in training into input groups using a numerical path integral (finite differences only, no autograd). The groups are pot, handles, each g2h vector, joint angles, velocities/accelerations, eef pos, quats and gripper state, for each robot. If the drop comes mostly from the arm's own relative position to the handle (g2h), a perception change there is the natural lever. If it comes from joint angles or velocities, the lever is proprioceptive.

```python
groups = {'pot_pos+quat':list(range(0,7)), 'handles':list(range(7,13)), 'g2h0':list(range(13,16)), 'g2h1':list(range(16,19))}
for r in [0,1]:
    b = 19+50*r
    groups[f'r{r}_joints(q,cos,sin)'] = list(range(b, b+21)); groups[f'r{r}_vel+acc'] = list(range(b+21, b+35))
    groups[f'r{r}_eefpos'] = list(range(b+35, b+38)); groups[f'r{r}_quats'] = list(range(b+38, b+46)); groups[f'r{r}_gripper'] = list(range(b+46, b+50))
def path_attr(Oa, Ob, rows, nstep=24):
    # integrated finite-difference attribution along straight path in raw obs space
    tot = {g:np.zeros((len(Oa), len(rows))) for g in groups}
    for i in range(nstep):
        t0, t1 = i/nstep, (i+1)/nstep
        Om = Oa + (Ob-Oa)*(t0+t1)/2
        for g, cols in groups.items():
            Op = Om.copy(); Op[:, cols] = Oa[:, cols] + (Ob[:, cols]-Oa[:, cols])*t1
            Oq = Om.copy(); Oq[:, cols] = Oa[:, cols] + (Ob[:, cols]-Oa[:, cols])*t0
            tot[g] += (preclip(Op)-preclip(Oq))[:, rows]
    return tot
Oa = Ro[:, 10]; Ob = Ro[:, 35]
att = path_attr(Oa, Ob, [1, 9])
print('total change row1, row9 (median):', np.median(preclip(Ob)[:,[1,9]]-preclip(Oa)[:,[1,9]],0).round(2))
for g in groups: print(f'  {g:22s}', np.median(att[g],0).round(2), ' mean', att[g].mean(0).round(2))
```