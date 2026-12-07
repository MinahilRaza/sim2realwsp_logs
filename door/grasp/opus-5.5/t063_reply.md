HYPOTHESIS: The weaker target fingers are pinned by the lever under the policy's advance push. The policy reads aperture only from finger 2 and so does not back off, which causes deep jams. The one-sided hold grip reads as "closed" and lowers the pull.

The grasp-stage check shows A1's main side effect. Once the lever is inside the gap and finger 1 is pushed at least 5 mm more open than finger 2 (292 states in 64 training episodes, 64 states in 13 target episodes), A1 raises the lateral push from about +1 to +13. It also lowers the z push (+11 → +6) and increases close commands (47% → 67%). It never produces retreats (no Δlat < -10). These changes are moderate and push toward a firmer grasp, but they alter learned behaviour in a stage that works in training. They exist because A1's linear term is proportional to the signed asymmetry (q1 + q2), which is negative in jams and positive in grasps. To see whether the jam relief and the grasp side effect can be separated, I will decompose A1 by layer-0 unit. I will apply the remap to one unit at a time (exact forward passes) and measure each unit's Δlat in deep-jam states versus grasp-stage states. If different units carry the two effects, a unit-selective remap (still a "what it reads" edit) could keep the relief and drop the side effect. If the same units carry both, A1 has to stay whole.

```python
def states_deep(Ob):
    out=[]
    for e in range(Ob.shape[0]):
        for t in range(300):
            if Ob[e,t,60]<0.025 and Ob[e,t,61]<-0.03 and np.linalg.norm(Ob[e,t,h2e])<0.05: out.append(Ob[e,t])
    return np.array(out)
def states_grasp(Ob, ph_):
    out=[]
    for e in range(Ob.shape[0]):
        for t in range(500):
            if ph_[e,t]==0 and np.linalg.norm(Ob[e,t,h2e])<0.06 and (Ob[e,t,60]+Ob[e,t,61])>0.005: out.append(Ob[e,t])
    return np.array(out)
S_deep = states_deep(Otg); S_gr = np.concatenate([states_grasp(Otr, ph_tr), states_grasp(Otg, ph_tg)])
print('deep-jam states (target):', len(S_deep), '| grasp states (both):', len(S_gr))
def unit_effects(S_):
    x_ = normalize(S_); pre0 = x_ @ Wor['W0'].T + Wor['b0']; h0_ = np.tanh(pre0)
    preA = x_ @ W_A1['W0'].T + W_A1['b0']; h0A = np.tanh(preA)
    base_out = np.clip(np.tanh(h0_ @ Wor['W1'].T + Wor['b1']) @ Wor['W2'].T + Wor['b2'], -1, 1)
    c_base = cmd_local_batch(S_, base_out)[:,1]
    eff = np.zeros((256,))
    for i in range(256):
        h_ = h0_.copy(); h_[:, i] = h0A[:, i]
        o_ = np.clip(np.tanh(h_ @ Wor['W1'].T + Wor['b1']) @ Wor['W2'].T + Wor['b2'], -1, 1)
        eff[i] = (cmd_local_batch(S_, o_)[:,1] - c_base).mean()
    return eff
eff_deep = unit_effects(S_deep); eff_gr = unit_effects(S_gr)
print('sum of single-unit effects: deep %.1f, grasp %.1f' % (eff_deep.sum(), eff_gr.sum()))
o_ = np.argsort(eff_deep)[:12]
print('top jam-relief units (dlat deep, dlat grasp):', [(int(i), round(eff_deep[i],1), round(eff_gr[i],1)) for i in o_])
o2 = np.argsort(-eff_gr)[:12]
print('top grasp side-effect units:', [(int(i), round(eff_deep[i],1), round(eff_gr[i],1)) for i in o2])
print('corr(eff_deep, eff_grasp) = %.2f' % np.corrcoef(eff_deep, eff_gr)[0,1])
```