HYPOTHESIS: The target environment delays every action by 2 control steps and uses a weaker joint tracking gain (kp about 30 instead of 50); the handle turn is force-limited while joint 1 advances at near free speed, so on rotated doors joint 1 reaches about 0.8 rad (where the policy stops pushing) before the handle reaches the 1.2 rad that releases the latch.

The helpers are usable: `decompose` gives, for one episode and a handle-angle window, each joint's contribution to gripper motion along the handle arc, the load on each joint in action units, the recorded and re-computed commands, and the tangent row of the Jacobian. I will now run it for the failing target episodes in two windows, the early turn (handle 0.3-0.85 rad) and the last stretch (0.85-1.1 rad), for both the original and the saved weights.

This shows which joints carry the turn, which are loaded to capacity, and where the saved edit actually adds motion along the arc. If joint 1 has a large positive tangent coefficient and a small load, it is the driver and speeding it up is good. If joints 2 and 3 have negative net contributions (back-driven) with loads above 1 action unit, they are the bottleneck and the saved edit's benefit must come from joints 0 and 1 and from the early window.

```python
def show_dec(e, lo, hi, D=tg, PL=PL_TG, delay=2):
    c_rec, c_new_o, loads, cmd_rec, cmd_o, rr, that = decompose(D, e, Wd=W_orig, PL=PL, delay=delay, lo=lo, hi=hi)
    _, c_new_e, _, _, cmd_e, _, _ = decompose(D, e, Wd=W_edit, PL=PL, delay=delay, lo=lo, hi=hi)
    return dict(r=rr, load=loads, cmd_rec=cmd_rec, cmd_edit=cmd_e, c_rec=c_rec, c_orig_model=c_new_o, c_edit_model=c_new_e)

for (lo, hi) in [(0.3, 0.85), (0.85, 1.1)]:
    print(f"\n######## window handle in ({lo}, {hi})  -- failing target episodes (mean over the 7)")
    acc = {}
    for e in fail_specific:
        d_ = show_dec(e, lo, hi)
        for k_, v_ in d_.items(): acc.setdefault(k_, []).append(v_)
    for k_ in ['r', 'load', 'cmd_rec', 'cmd_edit', 'c_rec', 'c_orig_model', 'c_edit_model']:
        m_ = np.mean(acc[k_], 0)
        extra = f"   sum {m_.sum():+.4f}" if k_.startswith('c_') else ""
        print(f"  {k_:13s}", np.round(m_, 3), extra)
    print("  (r = tangent m per rad of joint motion; load, cmd in action units; c_* = joint contribution to tangent speed m/s)")

print("\n######## same for the matched TRAINING episodes (no delay, training plant), window (0.85, 1.1)")
acc = {}
for e in fail_specific:
    c_rec, c_new, loads, cmd_rec, cmd_new, rr, that = decompose(tr, e, Wd=None, PL=PL_TR, delay=0, lo=0.85, hi=1.1)
    for k_, v_ in dict(r=rr, load=loads, cmd_rec=cmd_rec, c_rec=c_rec).items(): acc.setdefault(k_, []).append(v_)
for k_ in ['r', 'load', 'cmd_rec', 'c_rec']:
    m_ = np.mean(acc[k_], 0)
    extra = f"   sum {m_.sum():+.4f}" if k_.startswith('c_') else ""
    print(f"  {k_:13s}", np.round(m_, 3), extra)
print("PL_TG:", PL_TG, " PL_TR:", PL_TR)
```