HYPOTHESIS: In the target environment the arm's joint actuation is weaker and delayed (the same command gives about 1/1.54 of the training joint motion, roughly two steps late), so the handle-turning push from joint 1 is backed off by the policy's posture schedule before the latch releases at about 1.2 rad, and the handle stalls at 1.0-1.16 rad.

Run 83 settles episode 11. In training it is a poor-engagement case: the grip site stays 3-4 cm off the lever with the fingers fully open, the handle only reaches 0.78 rad, and it belongs with the other five training failures as an approach problem. In the target the same placement engages properly (distance 1.2-1.8 cm) and then stalls exactly like the other seven: handle 1.105 rad at joint 1 = 0.89 rad with the original a1 down to +0.23, creeping to 1.15 rad with a1 negative. So there are eight stall failures in the target, not seven, and all show the same mechanism. On the recorded stall states the edited policy commands +0.69 at joint 1 = 0.89 and +0.52 at 1.01, both above the roughly 0.45 stall threshold I measured, where the original commands +0.23 and +0.17. My two-state prediction of the final handle angle was only calibrated on the seven episodes that succeed in training, so I want to add episode 11 if the model functions are still in the kernel. First I will list which helper functions and calibration variables survive, so I can reuse them rather than re-derive them.

```python
import types
fn = sorted(k for k, v in globals().items() if isinstance(v, types.FunctionType) and not k.startswith("_"))
print("functions:", fn)
import numpy as np
arrs = sorted((k, getattr(v, "shape", None)) for k, v in globals().items() if isinstance(v, np.ndarray) and not k.startswith("_"))
print("arrays:", arrs[:120])
others = sorted(k for k, v in globals().items() if isinstance(v, (dict, list, tuple, float, int)) and not k.startswith("_"))
print("other vars:", others[:200])
```