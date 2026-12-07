HYPOTHESIS: the same velocity-gate misreading that closes the gripper early also releases it early in the target. Episode 13 let go at x of about 0.17 against a compartment edge at 0.10, while the matching training episode released right at the boundary.

Candidate A is saved as a checkpoint and the notes are written. Before deciding on the final strength I want to see whether the late-phase failures (early release in ep 13, ep 19 carrying but never placing) are explained by the same mechanism, since the success metric needs the whole sequence. I will decompose the a7 pre-clip value around the release in target ep 13 and in the matched training episode, and compare the original with candidate A on those same recorded observations. If the velocity group drives the release in the target, the rescaled policy should delay a7 turning negative there.

```python
import numpy as np
Wa = {k:np.load(f'/work/best_1/{k}.npy') if os.path.exists(f'/work/best_1/{k}.npy') else None for k in NAMES}
print({k:(v is not None) for k,v in Wa.items()})
```