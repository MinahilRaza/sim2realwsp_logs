HYPOTHESIS: the arm and gripper dynamics are identical; the change must be in the door assembly (mass/damping/friction/latch or handle spring), yet the policy already deviates during the free approach, so some door-related observation must differ before contact.

I have the normalisation constants; now I compute, for several matched episodes, the normalised observation differences over the approach phase (steps 10–60) and list which fields differ most at each time, plus the action difference. If door/handle fields (hinge, handle_qpos, door_pos) differ before contact, the door's resting state differs (e.g. it sags or the handle droops under a weaker spring); if only arm fields differ, the divergence is chaotic amplification of tiny numerical differences, which would make the target "difference" essentially contact dynamics.

```python
sd=np.sqrt(NORM['obs_var']+NORM['epsilon']); mu=NORM['obs_mean']
for i in [7,0,5]:
    print(f"=== ep {i} ===")
    for t in [5,10,20,30,40,50,60]:
        d=(O_tg[i,t]-O_tr[i,t])/sd
        top=np.argsort(np.abs(d))[::-1][:4]
        da=np.abs(A_tg[i,t]-A_tr[i,t]).max()
        print(f"t={t:3d} maxact diff {da:.3f} | "+", ".join(f"{fieldname(j)}[{j}] {d[j]:+.3f} (raw {O_tg[i,t,j]-O_tr[i,t,j]:+.4f})" for j in top))
```