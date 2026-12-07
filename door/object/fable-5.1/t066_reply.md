HYPOTHESIS: The target handle resists turning and springs back when released; its reaction shoves the compliant eef toward the robot while the fingers drift shut because a7 is sign-neutral in contact; in training the fingers are mechanically held open by the handle itself (stuck at 0.040 despite "close" commands), so the policy never learned to command "open" at the handle, and in the target the handle no longer holds them, the lever leaves the finger gap and the eef slides off.

Before refining further I want to verify the claim that in training the fingers are mechanically blocked by the handle (rather than opened by command), because it determines whether commanding "open" is a faithful restoration of the training contact geometry: in training near-handle states, finger displacement should be ≈0 regardless of the sign of a7 (blocked), whereas in target near states it should follow sign(a7) (free). I also check the distribution of finger openings in the training turn phase, and the finger response in the training episodes where the fingers were narrower (ep0: 0.028), to see whether partially closed fingers also occurred in successful training turns.

```python
def finger_response(O,A,mask,label):
    dq=(O[:,1:,60]-O[:,:-1,60]); s=np.sign(A[:,:-1,7]); m=mask[:,:-1]
    g=O[:,:-1,60]
    for lo,hi in ((0.0,0.02),(0.02,0.035),(0.035,0.05)):
        mm=m&(g>=lo)&(g<hi)
        print(f'{label} grip in [{lo},{hi}): n={mm.sum():5d}  dgrip|a7>0: {dq[mm&(s>0)].mean()*1000:+.3f} mm  dgrip|a7<0: {dq[mm&(s<0)].mean()*1000:+.3f} mm  (n+ {(mm&(s>0)).sum()}, n- {(mm&(s<0)).sum()})')
near_tr_mask=(D_tr<0.03)&(Otr[...,6]<0.3)&(Otr[...,13]>0.1); near_tg_mask=(D_tg<0.045)&(Otg[...,6]<0.3)&(Otg[...,13]>0.1)
finger_response(Otr,Atr,near_tr_mask,'TRAIN near(d<3cm,turning)')
finger_response(Otg,Atg,near_tg_mask,'TARGET near(d<4.5cm,turning)')
# training finger opening distribution during turn
g=Otr[mtr][:,60]; print('train turn-phase grip qpos percentiles 5/25/50/75/95:', np.percentile(g,[5,25,50,75,95]).round(3))
print('fraction of train turn steps with grip<0.03: %.2f ; episodes with mean turn grip<0.03: %s'%((g<0.03).mean(), [e for e in range(100) if Otr[e][mtr[e]][:,60].mean()<0.03]))
# ep0 train: finger trajectory and a7 in the turn
e=0; ts=np.where(mtr[e])[0]
print('train ep0 turn: t', ts[::8], '\n grip', Otr[e,ts[::8],60].round(3), '\n a7  ', Atr[e,ts[::8],7].round(2), '\n dy', Otr[e,ts[::8],11].round(3), ' dz', Otr[e,ts[::8],12].round(3))
```