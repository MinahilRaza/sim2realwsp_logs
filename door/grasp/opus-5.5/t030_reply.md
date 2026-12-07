HYPOTHESIS: The target gripper's fingers are weak (force-limited, about 0.05 m/s). The weak fingers get displaced asymmetrically under contact: finger 1 is blocked by the lever during the approach and levered open by the handle while pulling. The policy reads the gripper's state from finger 2 alone, so in the target it misjudges the aperture in every phase. That causes the approach jam (push from a false "open" reading) and, plausibly, weaker pulling.

The task-level metrics change my view of the global substitution. In the turn phase, arm effort along the handle-turning direction is essentially unchanged (training 16.8 → 16.2/15.8 mm). In the pull and hold phases the substitution increases pulling effort and closing, and on the target it moves the original policy's weaker values back toward training. For example, target pull effort goes from 44.7 to 51.3 mm with α = 0.5, against 51.7 in training, and target turn-phase a7>0 goes from 41% to 49%, which equals training's 49%. That suggests the finger-2-only reading distorts the policy's perception in the target throughout, not just in the jam. The physically natural fix is then to read the gripper aperture as the average of both fingers, (q1 - q2)/2 (α = 0.5). I'll check this directly: per phase, compare the mean finger readings and the perceived finger-2 input under the original, α = 0.5 and α = 1 readings between training and target. Target values under the substitution that match training better than the original reading would support the input-pathway fix. I'll also measure how much each α reduces the push in each jam episode.

```python
for nm,Ob,ph in [('train',O,ph_tr),('target',Ot,ph_tg)]:
    q1=Ob[...,60]; q2=Ob[...,61]
    for k,n in enumerate(['approach','turn','pull','hold']):
        m=ph==k
        print(f'{nm:6s} {n:8s} q1 {q1[m].mean():.4f} q2 {q2[m].mean():+.4f} | perceived q2: orig {q2[m].mean():+.4f} a0.5 {(0.5*q2[m]-0.5*q1[m]).mean():+.4f} a1 {(-q1[m]).mean():+.4f}')
# jam push by episode
for e,sl in [(7,slice(40,86)),(5,slice(50,250)),(16,slice(39,49)),(9,slice(40,280)),(14,slice(55,150))]:
    S=Ot[e,sl]; r=[]
    for al in [0,0.5,0.75,1.0]:
        Sa=obs_alpha(S,al) if al>0 else S; a=act(Sa,Wor); c=cmd_local_batch(Sa,a)
        r.append(f'a{al}: push {c[:,1].mean():+.0f}mm a7 {a[:,7].mean():+.2f}')
    print('target ep',e,' | '.join(r))
```