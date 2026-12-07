HYPOTHESIS: The target handle resists turning so at contact it does not yield under the descending gripper; the fingers, still only ~3.3 cm open, land on top of the ~6.8 cm-wide handle instead of straddling it, the policy then issues sign-neutral/closing a7 so the fingers never admit the handle, and the eef — pushing on top of a resisting handle — is shoved toward the robot and slides off at ≈0.9 rad before the latch releases.

The finger-response data settle the mechanism: in training near-handle states the fingers barely move in either direction (−0.13 mm/step closing, ≈0 opening) because the handle is between the pads and the integrated gripper command clamps it (ep0 even closes to 0.021 as the eef centres on the handle), whereas in the target the fingers move freely (−0.4…−0.6 mm/step closing) — the handle is not between them. The turning itself does not need the clamp (training ep2 turns 0.13→0.62 rad with fingers at 0.038–0.040), so holding the fingers fully open is a faithful restoration of the training contact geometry, and opening them a little earlier (H4 makes a7 negative from ~8 cm) ensures the handle fits into the 8 cm gap at contact. I now verify on the recorded target contact windows (t=40–60) that H4 commands "open" throughout, episode by episode, compared with the original.

```python
WH=current_weights()
a_orig=policy_act(W,Otg.reshape(-1,64))[:,7].reshape(20,500); a_H=policy_act(WH,Otg.reshape(-1,64))[:,7].reshape(20,500)
print('target contact window t=40..60: fraction of steps with a7<0, orig -> H4 ; grip at t=50/55/60 ; dist at t=45')
for e in range(20):
    print(f'ep{e:2d}: {(a_orig[e,40:61]<0).mean():.2f} -> {(a_H[e,40:61]<0).mean():.2f} | mean a7 {a_orig[e,40:61].mean():+.2f} -> {a_H[e,40:61].mean():+.2f} | grip {Otg[e,50,60]:.3f} {Otg[e,55,60]:.3f} {Otg[e,60,60]:.3f} | d45 {D_tg[e,45]:.3f}')
# same for training episodes (first 20): does H4 change the pre-contact window much?
a_trH=policy_act(WH,Otr[:20].reshape(-1,64))[:,7].reshape(20,500)
print('train t=40..60 p(a7<0): orig %.2f -> H4 %.2f ; t=25..40: orig %.2f -> %.2f ; t<25: %.2f -> %.2f'%((Atr[:20,40:61,7]<0).mean(),(a_trH[:,40:61]<0).mean(),(Atr[:20,25:40,7]<0).mean(),(a_trH[:,25:40]<0).mean(),(Atr[:20,:25,7]<0).mean(),(a_trH[:,:25]<0).mean()))
```