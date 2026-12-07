HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (its tip ends about 20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its hand at the handle site, never gets a finger behind the lever, only presses the tip, slips off at 0.75-1.08 rad and the latch never releases.

Run 82 listed my surviving helpers. The relevant ones for the late-turn question are `finger_tracks`, `finger_phase_stats`, `margins`, `hook_x` and the array `loc_true4`, which holds the true hand location implied by the V4 mapping for each training trajectory. I do not remember their exact conventions, so before using them I will print their source. With that I can compute, in the next run, the finger overlap behind the lever as a function of handle angle for training (tip at +25 mm) and for the predicted target behaviour under V4 (tip at -20 mm). The hypothesis and fix are supported if the predicted overlap stays positive with margin through the whole turn up to the release angle of 1.13 rad.

```python
import inspect
for fn_ in (finger_tracks, finger_phase_stats, margins, hook_x, eef_local, handle_frames):
    src = inspect.getsource(fn_)
    print(src[:1900])
    print('-----')
print('loc_true4', loc_true4.shape, 'delta4', delta4.shape, 'loc_tr', loc_tr.shape)
```