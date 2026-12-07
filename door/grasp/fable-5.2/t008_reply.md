HYPOTHESIS: The load on the gripper is larger in the target (handle return spring or door resistance stronger, or the gripper's holding force lower), so the handle forces the outer finger fully open and the policy's hold on the handle and door is marginal.

The late-episode table sharpens the picture: in every target episode finger 0 sits at its open limit (0.040) and finger 1 at its closed limit (0.000), whereas in training both fingers rest at intermediate positions squeezing the handle (finger 0 at 0.014-0.038, finger 1 at -0.003 to -0.009). So in the target the handle overpowers finger 0 completely. Either the handle pushes harder or the finger pushes back less; the first-step data showed tiny gripper differences as early as step 2 under identical actions, which is suspicious for a gripper change. I will now look at the very first steps at full precision (finger positions, velocities and the gripper command for all 20 matched pairs) to see whether the gripper's free-space response differs systematically, for example slower closing or lower force, before any contact occurs. A systematic sign-consistent difference in free finger motion would implicate the gripper actuator; no systematic difference would put the change back on the door mechanism.

```python
np.set_printoptions(precision=6, suppress=True, linewidth=220)
for e in [0,2,3,9,13]:
    print(f'--- ep {e}')
    for t in range(0,7):
        same = np.abs(Ta[e,:t+1]-Ga[e,:t+1]).max() < 1e-7
        print(f't={t} a7 tr {Ta[e,t,7]:+.4f} tg {Ga[e,t,7]:+.4f} | f tr {To[e,t,60]:.6f} {To[e,t,61]:.6f} v {To[e,t,62]:+.5f} {To[e,t,63]:+.5f} | f tg {Go[e,t,60]:.6f} {Go[e,t,61]:.6f} v {Go[e,t,62]:+.5f} {Go[e,t,63]:+.5f} | acts identical so far: {same}')
# is the difference systematic? finger0 diff (tg - tr) at t=2,3 vs sign of command
for t in [2,3]:
    d0 = Go[:,t,60]-To[:20,t,60]; d1 = Go[:,t,61]-To[:20,t,61]
    print(f't={t} finger0 diff', d0.round(6)); print(f't={t} finger1 diff', d1.round(6))
    print('   a7 at t-1 (train):', Ta[:20,t-1,7].round(3))
    print('   a7 at t-2 (train):', Ta[:20,t-2,7].round(3))
    print('   joint_acc diff max per ep:', np.abs(Go[:,t,42:49]-To[:20,t,42:49]).max(1).round(6))
```