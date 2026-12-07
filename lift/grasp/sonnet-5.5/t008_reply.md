HYPOTHESIS: the target's gripper (finger force, friction, or one finger's response) differs, so the grasp is a few mm off or weaker; this shows as a lower held cube, and in hard episodes the cube slips during the lift.

The held cube is about 3 mm lower on average in the target, while the cube-to-gripper vertical offset is almost unchanged (so the cube is not slipping in the hand, the whole hand is lower). In failed episodes (6, 15, 16) the cube only reaches 0.833 m although the arm goes up to 1.03 m, so the cube is left behind. Next I'll look at the two fingers separately, the lateral offsets, and the time evolution at the lift in ep 6 and ep 15 to see how the cube is lost.

```python
np.set_printoptions(linewidth=220, suppress=True)
# individual fingers in held phase
for e in [1,2,4,9,19]:
    print(e, 'finger56 tr/tg', O_tr[e,300:,56].mean().round(4), O_tg[e,300:,56].mean().round(4), 'finger57', O_tr[e,300:,57].mean().round(4), O_tg[e,300:,57].mean().round(4),
          'g2c xy', O_tr[e,300:,7:9].mean(0).round(4), O_tg[e,300:,7:9].mean(0).round(4))
print('--- ep 6 timeline (tr | tg): eef z, cube z, g2c x,y,z, fingers')
for e in [6,15]:
    print('ep',e)
    for t in list(range(84,132,4)):
        print(t, 'eefz', O_tr[e,t,47].round(3), O_tg[e,t,47].round(3), '| cubez', O_tr[e,t,2].round(3), O_tg[e,t,2].round(3),
              '| g2c', O_tr[e,t,7:10].round(3), O_tg[e,t,7:10].round(3), '| f', O_tr[e,t,56:58].round(3), O_tg[e,t,56:58].round(3))
```