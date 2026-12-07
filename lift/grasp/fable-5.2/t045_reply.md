HYPOTHESIS: the cube is heavier in the target environment – while it is held, the arm gets a consistent extra downward load (equivalent to an action offset of about +0.05 on joint 1, -0.026 on joint 3 and -0.023 on joint 5, or 0.09 mm of gripper sag per step), which the policy only cancels by settling lower, so holds are marginal and some lifts stall or drop.

Fitting the response model on training holds gives R² ≈ 1, and the target holds then show a highly consistent extra residual in every episode (joint 1: +0.10 to +0.15 mrad/step, with a training per-episode spread of only 0.004). The target's free-space residual is zero. This is the signature of extra weight in the hand, not of a controller or friction change. The policy's mean actions in the target hold shift by almost exactly the amount needed to cancel it (a1 by -0.052, a3 by +0.023, a5 by +0.022), but only because the gripper sits lower – its height feedback is a proportional loop with a steady-state error. Next I need to see how this load produces the actual failures. I will trace episodes 6, 16 and 18 (stall, jam, late lift) and episodes 0 and 8 (drop and re-grasp) against their training twins around the lift. The mass hypothesis predicts stalls and drops during the lift-up, with the arm commanding "up" while the cube lags or slips; if the failures instead start before the cube leaves the table, I need a second cause.

```python
def trace(i, ts, envs=('train', 'target')):
    print(f'\n=== episode {i} ===')
    for nm in envs:
        O, A, S = (To, Ta, Ts) if nm == 'train' else (Go, Ga, Gs)
        print(nm)
        print('  t        ', ' '.join(f'{t:6d}' for t in ts))
        print('  cube z mm', ' '.join(f'{(O[i,t,2]-0.8)*1000:6.1f}' for t in ts))
        print('  eef z mm ', ' '.join(f'{(O[i,t,47]-0.8)*1000:6.1f}' for t in ts))
        print('  g2c z mm ', ' '.join(f'{O[i,t,9]*1000:6.1f}' for t in ts))
        print('  g2c x mm ', ' '.join(f'{O[i,t,7]*1000:6.1f}' for t in ts))
        print('  g2c y mm ', ' '.join(f'{O[i,t,8]*1000:6.1f}' for t in ts))
        print('  opening  ', ' '.join(f'{opening(O[i,t]):6.1f}' for t in ts))
        print('  tilt deg ', ' '.join(f'{tilt_deg(O[i,t]):6.1f}' for t in ts))
        print('  a7       ', ' '.join(f'{A[i,t,7]:6.2f}' for t in ts))
        print('  a1       ', ' '.join(f'{A[i,t,1]:6.2f}' for t in ts))
        print('  a3       ', ' '.join(f'{A[i,t,3]:6.2f}' for t in ts))
        print('  a5       ', ' '.join(f'{A[i,t,5]:6.2f}' for t in ts))

trace(6, [0, 40, 70, 85, 90, 95, 100, 105, 110, 115, 120, 130, 150, 200, 300, 400, 499])
trace(16, [70, 80, 85, 90, 95, 100, 105, 110, 120, 140, 170, 200, 250, 300, 400, 499])
trace(18, [70, 80, 85, 90, 95, 100, 110, 130, 160, 200, 250, 300, 400, 420, 430, 499])
```