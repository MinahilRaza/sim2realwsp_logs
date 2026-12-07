HYPOTHESIS: robot0's gripper in the target environment actuates at about 0.53× the training speed, so the trained arm schedule lifts before robot0's fingers have closed. A correct anticipation has to fire about 7 steps before the policy's own close decision. In hover episodes that point lies below the 2 cm plateau; in fast approaches it lies at about the plateau height.

The timing-error distributions put every gated candidate on the same frontier: about 60% within ±3 steps of training timing and 5-7% far-early, against 85% far-late for the original. With rough failure costs per error type, best_3, C2 and D2 all come out at roughly 7-7.5% excess failure, against 9.2% for the original. That is a modest gain, and the far-early tail dominates the remaining cost. Reasoning about states predicts a specific structure. In a fast descent (2.5-5 mm/step) the state 7 steps before the close decision is about 2-3 cm above the handle, at the same height as the hover plateau. In a hover episode it is about 0.5 cm above, during the slow final descent. So height alone cannot gate the offset, and the state-level answer is speed near the plateau plus a term for the final slow descent. I will print time series for two hover episodes (1, 6), one plateau episode (22) and two fast ones (19, 5): height, descent speed, original a7 pre-activation, and each term's offset (202/31, 238, unit 0, unit 17). This shows which term fires prematurely in hover. It also shows whether any term is active in the slow final descent but not on the plateau.

```python
terms = {'A(202/31)':two_term(0.35,17,0), 'V238':vel_term(W_orig,0.35), 'U0':unit_term(W_orig,0,0.35), 'B17':two_term(0,17,0.2)}
for e in [1,6,22,19,5]:
    o=obs_tr[e]; tr_close = tc_tr[e]; t0=max(tr_close-30,5)
    seg=o[t0:tr_close+2]; pa=pre_out(W_orig, seg[None])[0,:,7]
    offs={k:offset(Wd, seg[None])[0] for k,Wd in terms.items()}
    print(f'--- ep {e} hover {int(hov_ep[e])} yaw {yrel[e]:+.0f} train close(sim train grip) t={tr_close}')
    print('  t   hz     vz(mm) d0    a7pre | ' + ' '.join(f'{k:>9s}' for k in offs))
    for i in range(0, len(seg), 3):
        t=t0+i; vz=(o[t,56]-o[t-1,56])*1000
        print(f' {t:3d} {o[t,15]:+.3f} {vz:+5.1f} {np.linalg.norm(o[t,13:16]):.3f} {pa[i]:+.2f} | '+' '.join(f'{offs[k][i]:+9.2f}' for k in offs))
```