HYPOTHESIS: the target environment alters the physical interaction during the grasp (fingers stop at a different opening, grasp-contact flag missing, cube pushed out or not lifted high enough), consistent with a change in cube/gripper physics such as friction or mass, but the arm itself may also differ since ep6 diverges before contact.

The failure modes in the target are: ep6 — the cube is held (grasp bonus present) but the arm only lifts the eef to ~0.84 and hovers with cube z ≈ 0.83, never reaching 0.84; ep15 — the fingers close past the cube (cube pushed away, fingers end fully closed at 0.0005); ep0 — the cube lifts but fingers stop wider and the grasp flag is absent. In ep6 the eef trajectory already differs at step 88 before the fingers touch the cube, so I need to check whether arm dynamics differ: I will track how the joint_pos / joint_vel / eef_pos difference grows from step 0 in several episodes (chaotic growth from float noise vs immediate systematic divergence), and compare the joint response to the same action (Δq per step vs commanded 0.05·a) in both environments during the free-motion phase.

```python
for i in [0, 6, 15]:
    print('ep', i)
    for t in [1,2,3,5,10,20,30,40,50,60,70,80,85,90,95,100]:
        d = otr[i,t]-otg[i,t]
        print(f'  t={t:3d} dq={np.abs(d[10:17]).max():.2e} dqd={np.abs(d[31:38]).max():.2e} dqdd={np.abs(d[38:45]).max():.2e} deef={np.abs(d[45:48]).max():.2e} dgrip={np.abs(d[56:58]).max():.2e} dcube={np.abs(d[0:3]).max():.2e} dact={np.abs(A_tr[i,t]-A_tg[i,t]).max():.2e}')
```