HYPOTHESIS: The target pot's body is larger (rim/handles +2.8 cm higher, handles 1.4 cm further out; mass ~unchanged). The policy's feedforward, contact-stopped approach brings the open fingertips onto the handle bars ~2.8 cm "early", before the gripper is over its grasp corner, and the arm jams. The lift also stops at about the training absolute height, leaving the bottom marginal.

There are no dead units in either layer (activation std ≥ 0.39 everywhere), so a dedicated new pathway would mean repurposing live units. In the target the pot-size cue σ is constant, so σ-dependent first-layer weights would act like a target-only bias shift. The design question becomes which internal or output change makes the approach right. First I need a better approach-quality metric than the rim zone: the outward position of the grip site when it first comes down to bar-contact height (site < 2.1 cm above the bar centre). Training should show ≈ −1.5 cm and jammed target episodes ≈ −4.3 cm. Then, as a pure feasibility check on the model (not a weight edit), I'll add an idealised Cartesian correction to the pre-clip actions during the approach: extra up, and optionally out, velocity mapped through the Jacobian pseudo-inverse and the fitted joint gain. This shows whether any approach-phase additive correction can restore the training-like crossing point, and roughly how large it must be.

```python
def crossing_out(traj, r, thr=2.1, smax=60):
    pf = pot_frame(traj[:, :smax], r)*100
    below = pf[..., 2] < thr
    idx_ = np.where(below.any(1), below.argmax(1), -1)
    o = np.array([pf[e, i, 0] if i>=0 else np.nan for e,i in enumerate(idx_)])
    return o, idx_
for nm, O_ in [('train rec', Otr), ('tg rec succ', To[S]), ('tg rec fail', To[~S])]:
    for r in [0,1]:
        o, i_ = crossing_out(O_, r)
        print(nm, 'robot', r, 'out at bar-height crossing: median', np.nanmedian(o).round(2), ' pct25/75', np.nanpercentile(o,[25,75]).round(2), ' step median', np.median(i_[i_>=0]))
beta_eff = {r: dyn[(r,'arm')][:,1]/(1-dyn[(r,'arm')][:,0]) for r in [0,1]}
def corr_policy(Wt, v_up, v_out, s_end=20):
    state = {'t':0}
    def fn(o):
        x, pre0, h0, pre1, h1, out = policy_forward(Wt, o)
        out = out.copy()
        if state['t'] < s_end:
            for r in [0,1]:
                q = o[:, 19+50*r:26+50*r]; u = unit_out(o, r)
                v = u*v_out; v[:,2] = v_up
                dq = dq_for(q, fkp[r], v)
                out[:, 8*r:8*r+7] += dq/beta_eff[r]
        state['t'] += 1
        return np.clip(out, -1, 1)
    return fn
for v_up, v_out in [(0,0), (0.0015,0), (0.002,0.0007), (0.0025, 0.001)]:
    tT,_ = rollout_fn(corr_policy(Wo, v_up, v_out), To[:,0], 45)
    o0,_ = crossing_out(tT, 0, smax=45); o1,_ = crossing_out(tT, 1, smax=45)
    print(f'model target, extra up {v_up*1000}mm/step out {v_out*1000}: crossing out r0 {np.nanmedian(o0).round(2)} r1 {np.nanmedian(o1).round(2)}  rel(out,up) r0 s20 {np.median(pot_frame(tT,0)[:,20]*100,0).round(1)} s30 {np.median(pot_frame(tT,0)[:,30]*100,0).round(1)}')
tR,_ = rollout_fn(corr_policy(Wo, 0, 0), Ro[:,0], 45); o0,_=crossing_out(tR,0,smax=45); o1,_=crossing_out(tR,1,smax=45)
print('model train orig crossing out', np.nanmedian(o0).round(2), np.nanmedian(o1).round(2))
```