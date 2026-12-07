HYPOTHESIS: The target carton is shorter in the vertical direction only (top about 3.7 cm lower in the world), and the policy's dive-and-close macro runs at a fixed world height tuned to the tall carton, so the fingers close above or at the short carton's top and then pinch the ridge, land half-closed on the top and tip it, or grip too high to hold it.

The side-by-side timelines settle the mechanism. Before contact the hand follows the same world-frame path in both environments (seed 1: grip-site z 0.967 to 0.951 at steps 70-94 in both) and starts its dive and its close at the same step. The close therefore keys on horizontal alignment and timing, not on height relative to the carton. In training the closing fingers meet the carton body at about z = 0.937-0.945. In the target at the same point the gap falls through 4.4-4.6 cm with nothing between the fingers, and the policy briefly re-opens while still descending. In seed 1 the retry pinches the ridge down to a gap of 0.8 cm. In seed 4 the carton starts tilting as the still-narrowed fingers come down around its top and is knocked over. Successes are the cases where the retry happens 2 cm lower (seed 9: close restarts at 4.5 cm above the origin, contact near 3 cm). A gate that keeps the fingers open until the grip site is about 2 cm below the carton top targets exactly this, and candidate C does that. Next I will check which helpers survive in the kernel (kinematics, counterfactual tools) so I can re-verify the gate's behaviour on recorded states without rebuilding everything.

```python
import types
names = [k for k,v in globals().items() if not k.startswith('_') and isinstance(v,(types.FunctionType,))]
print('functions:', names)
arrs = [(k, getattr(v,'shape',None)) for k,v in globals().items() if not k.startswith('_') and isinstance(v,np.ndarray)]
print('arrays:', arrs[:80])
others = [k for k,v in globals().items() if not k.startswith('_') and not isinstance(v,(types.FunctionType,types.ModuleType,np.ndarray))]
print('others:', others[:120])
print(open('/work/notes.md').read()[:6000])
```