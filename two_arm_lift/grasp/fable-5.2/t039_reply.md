HYPOTHESIS: The policy uses robot0's finger velocity as its "fingers still travelling" signal, which keeps the hand in its approach motion during closing and releases the lift when the fingers stop; in the target environment robot0's gripper slews at half rate (the only change found), so this signal is half as strong, the hand starts lifting before the fingers have clamped handle0, and the grasp is missed or misplaced.

Holding is not disturbed by the edit: in the 5,901 target hold states the finger speed is below 5 mm/s in 90% of cases and the lift command changes by at most 0.2 mm/step there; only the 0.36% of states with contact spikes above 30 mm/s change noticeably (+1.9 → -4.3), the same pattern as in training. One point I still want to understand physically is the sideways component of the "fingers travelling" command, because under the restored gate it acts about twice as long in target: if it points along the handle bar, the extra sliding is harmless; if it points across the bar (along the finger closing axis), the fingers would push the handle. I will express the commanded horizontal motion during finger travel in the hand's own frame (from the recorded hand orientation) and in the pot's frame, over the 96 arrival states, and likewise the actual hand displacement during training closings.

```python
def hand_axes(o):
    Rm=R.from_quat(o[57:61]).as_matrix(); return Rm   # columns = hand x,y,z axes in world
rows=[]
for e in range(100):
    f0=full0_tr[e]
    if f0<=0 or f0>150: continue
    lo=max(f0-12,0); tb=lo+int(np.argmin(obs_tr[e,lo:f0+3,56]))
    base=obs_tr[e,tb]
    O,c,p,v = synth_seq(base, 0.2, nsteps=28, c_start=-1.0, p_start=0.039)
    cmd_travel=cart_cmd(raw_out(W,O[4:8]))[0].mean(0); cmd_still=cart_cmd(raw_out(W,O[-2:]))[0].mean(0)
    dcmd=cmd_travel-cmd_still       # contribution of finger-travel signal
    Rm=hand_axes(base)
    hb=(obs_tr[e,tb,10:13]-obs_tr[e,tb,7:10]); hb[2]=0; hb/=np.linalg.norm(hb)  # pot axis handle0->handle1 (horizontal)
    bar=np.array([-hb[1],hb[0],0.0])                                           # horizontal direction perpendicular to it = along the handle bar
    cs=cs_tr[e]; disp=(obs_tr[e,f0,54:57]-obs_tr[e,cs,54:57])*1000 if cs>0 else np.full(3,np.nan)
    rows.append(dict(ep=e, hx_z=Rm[2,0],hy_z=Rm[2,1],hz_z=Rm[2,2],
        fingeraxis_dot_bar=abs(Rm[:2,1]@bar[:2])/np.linalg.norm(Rm[:2,1]),
        d_handx=dcmd@Rm[:,0], d_handy=dcmd@Rm[:,1], d_handz=dcmd@Rm[:,2],
        d_bar=dcmd@bar, d_radial=dcmd@hb, d_z=dcmd[2],
        t_bar=cmd_travel@bar, t_radial=cmd_travel@hb,
        disp_bar=disp@bar, disp_radial=disp@hb, disp_fingeraxis=disp@Rm[:,1], disp_handx=disp@Rm[:,0], bar_x=bar[0]))
da=pd.DataFrame(rows)
print('hand z-axis vertical component (should be ~ -1 if fingers point down):', da.hz_z.mean().round(2), ' |finger axis . bar| mean', da.fingeraxis_dot_bar.mean().round(2))
print('finger-travel signal contribution to command (mm/step), mean +- std:')
for c in ['d_handx','d_handy','d_handz','d_bar','d_radial','d_z']: print(f"  {c:10s} {da[c].mean():+6.1f} +- {da[c].std():4.1f}   mean|.| {da[c].abs().mean():5.1f}")
print('actual hand displacement during training closing (mm), mean +- std:')
for c in ['disp_bar','disp_radial','disp_fingeraxis','disp_handx']: print(f"  {c:16s} {da[c].mean():+6.1f} +- {da[c].std():4.1f}   mean|.| {da[c].abs().mean():5.1f}")
print('corr(d_bar, bar_x)', np.corrcoef(da.d_bar,da.bar_x)[0,1].round(2))
```