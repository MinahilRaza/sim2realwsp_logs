HYPOTHESIS: The target carton is about 3.8 cm shorter (its resting centre is 1.9 cm lower). The policy's anticipatory gripper close fires at the absolute hand height it learned in training, so in the target the fingers often clamp on the gable top instead of the body.

The last run compared two candidate edits: a perception shift ("P") and a contact-gated close ("A2", s0=-0.015). A2 removed most premature closing commands before the first clamp. It also raised close-to-open flipping in the target to about 12% of steps, which may cause chattering. The notes do not record how P and A2 were built. I first need to check whether the kernel still holds the variables and helper functions from the earlier runs, and list /work. If the helpers are there, I can reuse them. If not, I will rebuild the diagnosis variables (data, phases, clamp heights) before building the fixes again.

```python
import os, types
g = {k: type(v).__name__ for k, v in globals().items() if not k.startswith('_') and not isinstance(v, types.ModuleType)}
print(sorted(g.items())[:200])
print(os.listdir('/work'), os.listdir('/work/edited') if os.path.exists('/work/edited') else None)
print(open('/work/notes.md').read()[-3000:])
```