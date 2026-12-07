HYPOTHESIS: The target carton is shorter in the vertical direction only (top about 3.7 cm lower in the world), and the policy's dive-and-close macro runs at a fixed world height tuned to the tall carton, so the fingers close above or at the short carton's top and the grasp fails.

The kernel still holds my earlier helpers (forward kinematics, Jacobian, consistent hand displacement, Cartesian command, candidate builders) and the notes are intact. I do not remember their exact signatures, so I will print the source of the ones I need. That lets me re-verify the saved gate with dynamic-style counterfactuals rather than rewrite the kinematics. The specific check is on dive states from the failed target episodes: lower the hand consistently, keep the fingers open, and see whether the edited policy still dives and then commands a firm close once below the gate. If the edited policy closes firmly at 3-4 cm above the origin from a fully open hand and keeps descending above that, the gate does what the mechanism requires. If the close command there is weak or mixed, the gate alone is not enough.

```python
import inspect
for fn_ in (cand_C, displace, cart_cmd, open_fingers, fk_site, jac, raw_out):
    src = inspect.getsource(fn_)
    print(src[:1800]); print('-----')
print('Z_FLOOR', Z_FLOOR, 'TOP_RATIO', TOP_RATIO, 'base_off', base_off, 'tool_off', tool_off)
```