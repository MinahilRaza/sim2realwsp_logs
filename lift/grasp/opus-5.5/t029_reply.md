HYPOTHESIS: The target cube is about 3× heavier. Lift/hold commands carry payload compensation sized for the light cube, so marginal lifts stall (ep 6) and holds sag and creep lower (creep 5.6 vs 1.9 mm per 400 steps). Episodes also fail when a heavy cube rotates out of an off-centre grasp and the policy then does not recover (ep 15).

Grip firmness is ruled out as a lever: creep is unrelated to how often the policy briefly opens the gripper (corr −0.23 in training, +0.03 in the target), and ep 11 creeps 5.2 mm with zero loosening steps. The faster creep is simply the heavier cube, which a weight edit cannot change, so the fix must work through arm behaviour. Ep 15 deserves a closer look. After the cube fell out (t≈124) the gripper stayed fully closed (w ≈ 0.001) and the arm hovered 5 cm from the cube until the end, while the training twin recovered from its own drop by reopening and regrasping. I will trace ep 15 target after the drop (a7, vertical command, gate units 125/64/191/218, distance) and compare it with training recoveries after drops (eps 0, 8, 15). A difference in what the policy reads would show whether the stuck state is a new failure mode or ordinary recovery behaviour that happened not to trigger.

```python
print('EP15 TARGET after drop'); trace(Otg,15,[120,124,130,140,160,200,250,300,400,499])
print('a7 t124-160', Atg[15,124:160,7].round(1))
print('EP15 TRAIN around its drop')
cz=Otr[15,:,2]; dropt=np.where((cz[:-1]>0.84)&(cz[1:]<0.84))[0]; print('train ep15 drop times', dropt[:5])
t0=dropt[0]; trace(Otr,15,[t0-4,t0,t0+4,t0+10,t0+20,t0+40,t0+60,t0+80])
print('a7 after drop', Atr[15,t0:t0+40,7].round(1))
```