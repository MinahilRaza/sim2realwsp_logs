HYPOTHESIS: The target pot body is ~1.2x larger (handles 2.8 cm higher, 1.4 cm further out); the policy's descent is feed-forward (ignores height inputs) so the fingertips land on top of the handle loop/wall while still 4–9 cm inboard of the bar, friction stalls the arm, and the gripper never reaches the bar.

All helpers are intact (build_float is the saved candidate 2; rel_traj gives the handle-frame relative vector; Jz0m/Jz1m the z-Jacobian rows). Now the new offline check: in the 100 training episodes, find "stall-like" states for each arm (rel_up within the gate band, |zdot| < 0.6 mm/step, pot on the table, arm not yet grasping) and trace what happened in the following 30 steps — did the arm end up grasping, and did the recovery involve the hand rising slightly while continuing outward (which is what the float imitates) or something else? I will also print the source of rel_traj / finger_positions / gate_cond to make sure I use them consistently. If training recoveries from such states go via "small rise + outward slide → grasp", that supports the float; if they retract or stay stuck, the float's premise is weaker.

```python
for fn in ['rel_traj','gate_cond','finger_positions','intended_motion','eef_speed']:
    if fn in globals() and callable(globals()[fn]):
        try: print('----',fn); print(inspect.getsource(globals()[fn])[:1200])
        except Exception as e: print(fn,'no source',e)
print(type(O_tr), getattr(O_tr,'shape',None), type(O_tg), getattr(O_tg,'shape',None))
print('Jz0m', np.round(Jz0m,3), 'Jz1m', np.round(Jz1m,3))
```