HYPOTHESIS: The target pot's body is larger (rim/handles +2.8 cm higher, handles 1.4 cm further out; mass ~unchanged). The policy's approach is a feedforward shoulder-forward sweep (joint 1 clipped at +1, stopped only by contact) that carries the open gripper both down and inward, onto the taller pot structure, before it is over its grasp corner. The lift also stops at about the training absolute handle height, leaving the bottom marginal.

Outcome versus pot yaw shows no clean pattern (failures at yaw offsets −50…+50°), so the problem is general rather than tied to an approach angle. Joint 1 pitching forward moves the gripper both down and toward the pot. The target handle is higher and closer to the robot, so the needed shoulder sweep is smaller. I'll check this quantitatively with the FK Jacobian at training grasp configurations: if Δq1 ≈ −0.06 rad gives about +2.8 cm up and +1.4 cm out, a "smaller shoulder sweep" is the single physical correction needed. I'll also print the shoulder angle over the approach (home → grasp) in training and target, to see how large the sweep is and whether the target arm sweeps as far.

```python
for r in [0,1]:
    g = Ptr[..., 2+r]
    Og = Otr[g][::50]
    J = jac6(Og[:, 19+50*r:26+50*r], fkp[r])[:, :3, :]  # world
    # pot-frame components for each joint column
    Jp = np.stack([to_potframe_vec(Og, r, J[:, :, j]) for j in range(7)], -1)  # (N,3,7)
    print(f'robot{r} grasp-config Jacobian (pot frame out,lat,up) per joint, cm per 0.06 rad:')
    print('   ', (np.median(Jp,0)*0.06*100).round(2).T.tolist())
    # least-norm joint change for (out+1.4, up+2.8) (no orientation constraint) vs shoulder-only
    q1 = np.stack([Otr[:, s, 20+50*r] for s in [0,10,20,30,40,60]],1); q1t = np.stack([To[:, s, 20+50*r] for s in [0,10,20,30,40,60]],1)
    print('   shoulder q1 median at steps 0,10,20,30,40,60: train', np.median(q1,0).round(3), ' target', np.median(q1t,0).round(3), ' target-fail', np.median(q1t[~S],0).round(3))
```