The stalls are strikingly uniform. Every failed episode except ep 9 ends with the handle at 1.03–1.16 rad, hinge about 0.04, and nearly identical pre-clip outputs. j2 is about +1.6 and j3 about +1.8, both past the clip, while j0 is only 0.43 and j1 is −0.2. In the matching training pull phase, j0 and j1 are about 0.9. That points to a fixed point at a different arm configuration, with the saturated joints unable to supply more. I need to know what blocks the arm there: a joint limit, a contact with the door, or a force balance. I'll compare the stalled target state with the matched training episode at the same handle angle, and check velocities and joint-limit proximity.

```python
np.set_printoptions(precision=3, suppress=True, linewidth=200)
Oq = lambda o: o[..., 14:21]
lim_lo = np.array([-2.8973,-1.7628,-2.8973,-3.0718,-2.8973,-0.0175,-2.8973])
lim_hi = np.array([ 2.8973, 1.7628, 2.8973,-0.0698, 2.8973, 3.7525, 2.8973])
fails = [2,4,5,11,12,13,14,15]
for e in fails[:5]:
    ot = tg['obs'][e]; otr = tr['obs'][e]
    # train time where handle first crosses 1.05
    ti = np.argmax(otr[:,13] > 1.05) if (otr[:,13] > 1.05).any() else -1
    print(f'--- ep {e}  train succ={bool(tr["success"][e])}  train t(h>1.05)={ti}  target stall start t={np.argmax(ot[:,13]>1.0)}')
    print(' tgt q end   ', Oq(ot)[-1], ' |dq|max', np.abs(ot[-50:,35:42]).max().round(4))
    print(' trn q @h1.05', Oq(otr)[ti])
    print(' trn q end   ', Oq(otr)[-1], 'trn hinge end', otr[-1,6].round(3))
    print(' margin to lim (tgt end): lo', (Oq(ot)[-1]-lim_lo).round(2), 'hi', (lim_hi-Oq(ot)[-1]).round(2))
    print(' tgt h2e end', ot[-1,10:13], ' trn h2e @1.05', otr[ti,10:13], 'trn end', otr[-1,10:13])
    print(' tgt eef end', ot[-1,49:52], ' handle_pos end', ot[-1,3:6], ' door_pos', ot[-1,0:3])
    print(' trn eef @1.05', otr[ti,49:52], ' handle_pos', otr[ti,3:6])
    print(' grip q tgt end', ot[-1,60:62], ' trn @1.05', otr[ti,60:62], ' tgt grip act mean last50', tg['actions'][e,-50:,7].mean().round(2))
```