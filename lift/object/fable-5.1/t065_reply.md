HYPOTHESIS: The target cube is larger and heavier; besides the hover sag (fixed by A+B+D), the policy's lateral approach has a ~36 % proportional tracking error plus a ≈+0.4 cm constant bias along the finger axis, because its lateral command weights the arm's own absolute displacement more than the cube's; removing the absolute-y pull and the bias centres the descent — but the same absolute pull is what anchors the arm laterally while holding, so removing it everywhere risks an unbounded lateral drift in hover.

This is a serious red flag for L04: at the recorded hover states the saved network commands a steady −y lateral push (joint-2 mean −0.28/−0.35, vy proxy ≈ −0.008/−0.010 vs ≈0 for the original), growing with how far −y the arm already is (corr 0.98 with eef_y), i.e. a constant drift with no restoring force (or even positive feedback) during the 400-step hover — the original policy instead parks the arm at y ≈ −1.5 cm with a −0.020/cm restoring response. A lateral drift of the whole arm over 20 s would leave the workspace and likely lose the cube, so L04 cannot stay as is. I will decompose which component (eef_y removal, joint removal, gated shift) produces the hover push and measure hover lateral stability (d vy / d whole-system y shift) for each variant; the fix will have to keep an anchoring restoring term in hover (e.g. keep the absolute pull but cancel only its effect on the descent set point, or restore the eef_y anchor at hover configurations).

```python
def hover_lateral(Wd, Oh):
    f=lambda O_: act_w(Wd,O_); b_=vlat(f(Oh))
    stab = (vlat(f(cube_and_arm(Oh,0.01)))-b_)[:,1].mean()      # whole system moved +1cm y
    arm = (vlat(f(move_arm(Oh,(0,0.01))))-b_)[:,1].mean()
    O2=Oh.copy(); O2[:,1]+=0.01; O2[:,8]+=0.01; cube=(vlat(f(O2))-b_)[:,1].mean()
    return b_[:,1].mean(), stab, arm, cube
for Wd,lab in [(Wbase,'base A+B+D'),(Ve,'eef_y removed'),(Vj,'joints removed'),(V1,'V1 both'),(L04,'L04 (saved)')]:
    r_tr=hover_lateral(Wd,O_hover_tr); r_tg=hover_lateral(Wd,O_hover_tg)
    print('%-15s train hover: vy %+.5f stab(d vy/dcm whole) %+.4f arm %+.4f cube %+.4f | target: vy %+.5f stab %+.4f arm %+.4f cube %+.4f' % ((lab,)+r_tr+r_tg))
# original network for reference
Worig={k:load_original(k) for k in NAMES}
r=hover_lateral(Worig,O_hover_tg); print('original target hover: vy %+.5f stab %+.4f arm %+.4f cube %+.4f' % r)
# where would the base/original hover equilibrium be in y? vy vs whole-system shift
for Wd,lab in [(Worig,'orig'),(Wbase,'base'),(L04,'L04')]:
    v=[vlat(act_w(Wd,cube_and_arm(O_hover_tg,d)))[:,1].mean() for d in [-0.03,-0.02,-0.01,0,0.01,0.02,0.03]]
    print('%-5s target hover vy vs whole-system y shift [-3..+3cm]:' % lab, np.round(v,4))
```