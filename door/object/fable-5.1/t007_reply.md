HYPOTHESIS: in the target the handle/door respond differently to contact (likely a lighter/less-resistive handle or door), so the handle turns faster than the policy expects, the gripper ends up misaligned (offset in y and below the handle), and the fingers close completely on nothing while the handle springs back.

In ep0 the target handle is at 0.71 rad at step 100 vs 0.52 in training — it turns faster, not slower — while the eef is ~2 cm offset in y and ~1 cm below the handle rather than centred; at step 170 the fingers close to 0.001 (fully shut, nothing between them) and the handle springs back. So the gripper loses the handle. I will now quantify, over all 20 pairs, the sign and size of early differences right after first contact (handle_qpos, hinge, eef motion) to establish the direction of the dynamics change (handle easier vs. harder to turn; door easier vs harder to swing), and check joint tracking error during contact to see whether contact forces differ.

```python
rows=[]
for e in range(20):
    diff = np.abs(o_tr[e]-o_tg[e]).max(axis=1); t0 = int(np.argmax(diff>1e-6))
    r=[e,t0]
    for dt in [0,2,5,10]:
        t=t0+dt; r += [o_tg[e,t,13]-o_tr[e,t,13], o_tg[e,t,6]-o_tr[e,t,6]]
    r += [o_tr[e,t0,13], o_tg[e,t0,13], np.linalg.norm(o_tr[e,t0-1,10:13])]
    rows.append(r)
df=pd.DataFrame(rows,columns=['ep','t0','dhq0','dhinge0','dhq2','dhinge2','dhq5','dhinge5','dhq10','dhinge10','hq_tr_t0','hq_tg_t0','dist_before'])
print(df.round(4).to_string())
```