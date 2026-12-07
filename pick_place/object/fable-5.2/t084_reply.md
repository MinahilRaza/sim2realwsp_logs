HYPOTHESIS: The target carton is shorter (top about 5.7 cm above its origin instead of 7.5 cm), and the policy's timed, height-blind finger closing during the dive therefore meets the carton's top edge instead of its sides, so the carton is pinched, tipped or gripped too high and lost.

R3 is the C3 gate plus a roll term with k_r = 0.025 m. Using the run-80 table, the plain grip-site depth at first touch separates the 20 target episodes with a 0.39 cm margin (failures at most 1.35 cm, successes at least 1.74 cm). Subtracting 2.5 cm times the roll reading shrinks that margin to about 0.07 cm, because seed 3 succeeded at 1.74 cm with a strongly rolled hand. So the data do not support the roll term, and R3 would let low-roll cases close at 1.2–1.4 cm, inside the failure range; I am keeping C3.

The remaining weakness is that every check so far is a single-step forward pass. I want one integrated closed-loop check of the free-space approach, using a joint-tracking model fitted to the recorded data together with the forward kinematics I already validated. It would predict, for many initial states, the depth at which the fingers first touch the short carton under the original and edited weights. First I need the source of my existing helpers so I can reuse them. The check is useful only if the model reproduces the recorded first-touch depths under the original weights.

```python
for fn in ['first_move','fk_site','fk_flange','jac','displace','set_q','set_qv','zero_vel','set_fingers','set_fingers2','field_at','horiz_geom','quat_to_R','quat_tilt','open_fingers','raw_out','cmd_at','pad_heights']:
    if fn in globals() and callable(globals()[fn]):
        try:
            print('=====',fn); print(inspect.getsource(globals()[fn]))
        except Exception as ex:
            print('no source for',fn,ex)
print('DH',DH); print('base_off',base_off,'tool_off',tool_off)
```