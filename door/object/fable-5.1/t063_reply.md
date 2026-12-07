HYPOTHESIS: The target handle resists turning; its reaction shoves the compliant eef toward the robot, the fingers (caging the lever in training) drift shut because a7 is sign-neutral in contact, the lever escapes the finger gap and the eef slides off at ≈0.9 rad before the latch releases; half-closed fingers also spuriously attenuate the learned push.

No unit is a clean distance gate, but unit 79 has exactly the needed profile in both envs: ≈+1 far from the handle and when the door is open, −0.3…−0.7 in contact with the door closed, and it already feeds a7 with +0.07 (i.e. the policy's existing weak "open at the handle" pathway). Adding δ to W2[7,79] and subtracting δ from b2[7] leaves a7 unchanged far away and after the door opens, and shifts it by −(1…1.7)δ only near the handle, identically in both environments. Before testing it I check the second anomaly in the target: episodes 0 and 7 turned the handle fully (1.56/1.44) yet the door opened only to 0.16/0.19, which could indicate a stiffer door hinge as well; I compare door-opening speed after latch release in target vs training.

```python
def open_profile(O,e):
    h=O[e,:,6]; t_rel=int(np.argmax(O[e,:,13]>1.26)) if (O[e,:,13]>1.26).any() else -1
    return t_rel, h[t_rel:t_rel+80:10].round(2) if t_rel>=0 else None
for e in (0,1,7,19):
    print(f'ep{e} TARGET release t={open_profile(Otg,e)[0]} hinge after: {open_profile(Otg,e)[1]} | handle after: {Otg[e,open_profile(Otg,e)[0]:open_profile(Otg,e)[0]+80:10,13].round(2)}')
    print(f'ep{e} TRAIN  release t={open_profile(Otr,e)[0]} hinge after: {open_profile(Otr,e)[1]} | handle after: {Otr[e,open_profile(Otr,e)[0]:open_profile(Otr,e)[0]+80:10,13].round(2)}')
# door opening speed: hinge increase per 10 steps while 0.05<hinge<0.35 and handle>1.26
def door_speed(O):
    v=[]
    for e in range(O.shape[0]):
        h=O[e,:,6]; m=np.where((h[:-10]>0.05)&(h[:-10]<0.35)&(O[e,:-10,13]>1.26))[0]
        if len(m): v.append((h[m+10]-h[m]).mean())
    return np.array(v)
print('door speed (rad/10 steps) train mean %.3f (n=%d), target %.3f (n=%d) values %s'%(door_speed(Otr).mean(),len(door_speed(Otr)),door_speed(Otg).mean(),len(door_speed(Otg)),door_speed(Otg).round(3)))
# target ep0: what happens around release
e=0; t0=open_profile(Otg,e)[0]
for t in range(t0-10,t0+90,10):
    o=Otg[e,t]; print(t, 'handle %.2f hinge %.2f dist %.3f h2e %s grip %.3f a7 %+.2f push %.2f'%(o[13],o[6],np.linalg.norm(o[10:13]),o[10:13].round(3),o[60],Atg[e,t,7],push(Atg[e,t:t+1])[0]))
```