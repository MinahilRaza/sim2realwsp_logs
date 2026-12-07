HYPOTHESIS: The target gripper's fingers are weak (force-limited, about 0.05 m/s). They are displaced asymmetrically by contact (blocked by the lever during the approach, levered open while holding), and the policy reads the gripper only through finger 2. So in the target it pushes in against a blocked door-side finger, causing the approach jam, and pulls less when finger 2 reads "closed".

Two checks support reading the handle-side finger. In all 120 recorded episodes the handle sits on finger 1's side of the hand during the close approach (local y > 0, minimum 0.004). And the substitution's approach-phase changes are concentrated almost entirely in the jam episodes (5, 7, 9, 16, with |Δa| 0.07–0.25 at α = 1 against about 0.01 elsewhere). Adding the same substitution to the finger-velocity inputs only adds changes in turning and pulling (where finger velocities are asymmetric in training too) without a clear benefit, so I'll keep the edit to positions. To choose between α = 0.5 (average aperture) and α = 1 (handle-side finger), I'll compare the full 3-D commanded push for the jam episodes against the push pattern at the recorded escapes. The escapes showed local z turning positive and y collapsing. If α = 1 reproduces the escape pattern in episodes 5 and 16 and α = 0.5 doesn't, α = 1 is the physically required strength.

```python
for e,sl in [(7,slice(40,86)),(5,slice(50,250)),(16,slice(39,49)),(9,slice(40,280))]:
    S=Ot[e,sl]; r=[]
    for al in [0,0.5,1.0]:
        Sa=obs_alpha(S,al) if al>0 else S; c=cmd_local_batch(Sa,act(Sa,Wor))
        r.append(f'a{al}: [{c[:,0].mean():+.0f},{c[:,1].mean():+.0f},{c[:,2].mean():+.0f}] (frac y<+15: {(c[:,1]<15).mean():.2f})')
    print('ep',e,' | '.join(r))
# escape reference: post-escape states in ep7 (86-95) and ep16 (49-55), original policy
for e,sl in [(7,slice(86,96)),(16,slice(49,56))]:
    c=cmd_local_batch(Ot[e,sl],At[e,sl]); print(' escape ep',e,'orig push mean', c.mean(0).round(0))
```