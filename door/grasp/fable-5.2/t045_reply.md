HYPOTHESIS: The target gripper is weak (finger speed capped near 0.05 m/s versus 0.157 in training), so finger 0 cannot open while its tip overlaps the handle in depth; the policy reads opening almost only from finger 1, believes the gripper is open and keeps pushing, and later under-commands the pull.

The traces sharpen the picture: in ep7 and ep9 finger 0 sits fully closed (about 0.000) while finger 1 is fully open, with the handle about 38 mm ahead of the grip site in depth, which is where the fingertip is. Finger 0 then starts moving at the 0.05 m/s cap the moment the handle's offset along the finger axis shrinks slightly. So the weak finger is blocked from opening by the handle beside its tip, and it frees as soon as the geometric overlap is removed; once free it needs about 14 steps to open. That supports the retreat idea, since backing off in depth removes the overlap. It raises a new question, though: the injected shift is a fixed vector, so I must check the retreat is self-limiting and does not carry the arm far away during those 14 steps. I will read the remaining helper sources and then evaluate the edited policy on real approach-phase states at various depths with the finger readings set to the stuck pattern. A retreat that shrinks or turns into advance as depth grows would confirm a stable standoff; a constant retreat at all depths would be a concern.

```python
for fn in ['build_gate', 'with_fingers', 'ref_entry', 'gate_val', 'ideal_obs', 'cmp_disp', 'fit_dir', 'lag_gate']:
    try:
        src = inspect.getsource(globals()[fn])
        print(src[:1800]); print('-----')
    except Exception as ex:
        print(fn, 'source unavailable', ex)
print('J (7x3) local disp per rad:\n', J)
print('adv_dir', adv_dir, 'g_pull', g_pull)
print('U', U if 'U' in globals() else None)
```