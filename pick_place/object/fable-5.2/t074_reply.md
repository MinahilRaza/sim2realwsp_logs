HYPOTHESIS: The target carton is shorter in the vertical direction only (top about 3.7 cm lower in the world), and the policy's ballistic approach closes at a height timed for the tall carton, so on the short carton the first touch comes at the top edge and tips or pinches it; far cartons, where the trigger comes late and low, are hit hardest.

The sideways field completes the picture of the grasp the policy learned. With open, static fingers the hand holds the carton about 1 cm toward one finger for near cartons and about 0.4 cm for far ones. A closing-velocity reading then commands a strong sweep the other way (+19 to +23 mm per step for near cartons, about +40 for far ones), which centres the carton as the fingers arrive. Under the gate the hand reaches the release height in that same open-fingered pre-close state and then runs the unchanged close-and-sweep, so the grasp is the policy's own first closing phase carried out lower. Together with the earlier results (the dive continues at every height, an overshoot past the carton is tolerated, the release is 1.7 cm below the top, and a physical lower stop sits near 2.8 cm), I am keeping the saved gate C3. For the final comparison I now want all candidates measured on the same footing in both environments. The measures are the close fraction on open-fingered dive states above the top zone and at grasp height, the close fraction while holding a lifted carton, and the size of the arm-action change, for the original, the input re-referencing (A), the height-reading gain (B), the gripper bias (E) and the gate. I will also confirm the saved gate gives the same outputs in single precision.

```python
WB = cand_B(); WE = cand_E()
print('cand_B defaults:', inspect.signature(cand_B), '| cand_E defaults:', inspect.signature(cand_E))
def summarize_cand(W):
    out=[]
    for XBs, hi_h, lo_h in ((Xb, 0.055, 0.033), (Xb_tr, 0.072, 0.050)):
        _,_,g_hi,c_hi,_ = field_at(XBs, W, hi_h, 0.0, 0.85); _,_,g_lo,c_lo,_ = field_at(XBs, W, lo_h, 0.0, 0.85)
        zz_hi = field_at(XBs, W, hi_h, 0.0, 0.85)[1]
        out += [c_hi, c_lo, zz_hi]
    for d in (tg, tr):
        obs = d['obs'].reshape(-1,64).astype(np.float64); E = d['obs'].shape[0]; tt_ = np.tile(np.arange(500),E)
        g = np.roll(d['phases'][:,:,1].reshape(-1),1); g[tt_==0]=False; m = obs[:,9]-0.8; mk = g&(m>=0.10)
        ro = raw_out(Worig, obs[mk]); rn = raw_out(W, obs[mk])
        pl = np.roll(d['phases'][:,:,4].reshape(-1),1)&~g; pl[tt_==0]=False
        idx = np.where(pl)[0][::7]
        da = np.abs(np.clip(raw_out(Worig, obs[idx])[:,:7],-1,1)-np.clip(raw_out(W, obs[idx])[:,:7],-1,1)).mean()
        out += [(rn[:,7]>0).mean(), da]
    return out
cols = ['tg close above top zone (h .055)','tg close at grasp height (h .033)','tg cmd dz above','tr close above (h .072)','tr close at grasp height (h .050)','tr cmd dz above','tg hold-lifted close','tg arm change after place','tr hold-lifted close','tr arm change after place']
tab = pd.DataFrame([summarize_cand(W_) for W_ in (Worig, WA, WB, WE, C1, C3)], columns=cols, index=['original','A re-reference','B rel_z gain','E gripper bias','C1 gate c6','C3 gate c10 (saved)'])
print(tab.round(2).T.to_string())
# single-precision check of the saved edit
W32 = {n: Wsv[n].astype(np.float32) for n in Wsv}
o64 = raw_out(Wsv, S_all[::7]); 
x32 = np.clip(((S_all[::7] - NORM['obs_mean'])/np.sqrt(NORM['obs_var']+NORM['epsilon'])), -NORM['clip_obs'], NORM['clip_obs']).astype(np.float32) if isinstance(NORM, dict) else None
if x32 is not None:
    h0_32 = np.tanh(x32 @ W32['W0'].T + W32['b0']); h1_32 = np.tanh(h0_32 @ W32['W1'].T + W32['b1']); o32 = h1_32 @ W32['W2'].T + W32['b2']
    print('float32 vs float64 raw outputs: max abs diff %.4f, gripper sign disagreements %d of %d'%(np.abs(o32-o64).max(), int(((o32[:,7]>0)!=(o64[:,7]>0)).sum()), len(o64)))
```