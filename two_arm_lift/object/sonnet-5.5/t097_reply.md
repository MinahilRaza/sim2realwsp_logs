HYPOTHESIS: The target pot is scaled 1.2x, so its handle bars sit 2.8 cm higher and 1.4 cm farther out. The policy's saturated feedforward approach has no height feedback relative to the handle, so it reaches bar height about 5 cm inward. The outer finger lands on top of the bar (or the inner finger on the rim), and the policy keeps pressing down, so the gripper stays stuck. A secondary effect: it holds the pot about 2.8 cm lower than in training.

The policy's own gripper command separates the two situations well:
- **Stalled:** mostly "open" (pre-clip -0.54/-0.63 in the target, 86-95% negative).
- **Pre-grasp:** "close" (+0.57 to +0.77, more than 90% positive).

The grip site also sits about 2 cm above `handle_xpos` when stalled, against -1.6 to +0.4 cm when held or pre-grasp. A fixed linearisation of the gripper output through layer 1 reproduces it from h0 (corr 0.87/0.93, sign agreement 95%), so one h1 gate unit can read "the policy still wants the gripper open". The planned recovery drive is gated by cue on AND gripper commanded open AND gripper less than about 3 cm above the handle.

That design hovers forever if the policy never commands "close" while the drive holds the gripper a little above the bar. To check, I will tabulate the gripper pre-clip value against height above the handle and true inward offset, for open-finger states. The design is safe if the policy commands close (pre-clip > 0) once the offset is small (< 2 cm) even 1-3 cm above the handle. If it only closes at or below handle height, the drive must fade out before that height.

```python
hb = [-0.03,-0.01,0.0,0.01,0.02,0.03,0.05]; rb = [-0.03,0.01,0.02,0.03,0.05,0.10]
for env, D, dA, dB in [('TR',tr,d0r,d1r),('TG',tg,d0t,d1t)]:
    O_ = D['obs'][:, :200]
    for r, d_ in ((0,dA),(1,dB)):
        inward = (-d_[:, :200, 1]) if r==0 else d_[:, :200, 1]
        hz = -O_[..., 15+3*r]; op = O_[..., 65+50*r] > 0.03
        gp = preclip_all(orig, O_.reshape(-1,119))[:, 8*r+7].reshape(O_.shape[:2])
        tab_ = np.full((len(hb)-1, len(rb)-1), np.nan); cnt = np.zeros_like(tab_)
        for i_ in range(len(hb)-1):
            for j_ in range(len(rb)-1):
                mm = op & (hz>=hb[i_]) & (hz<hb[i_+1]) & (inward>=rb[j_]) & (inward<rb[j_+1])
                cnt[i_,j_] = mm.sum()
                if mm.sum()>=15: tab_[i_,j_] = gp[mm].mean()
        print(f'{env} r{r} grip preclip (rows height {hb}, cols inward {rb}):')
        print(pd.DataFrame(np.round(tab_,2), index=[f'h{hb[i]*100:+.0f}..{hb[i+1]*100:+.0f}' for i in range(len(hb)-1)], columns=[f'in{rb[j]*100:.0f}..{rb[j+1]*100:.0f}' for j in range(len(rb)-1)]).to_string())
```