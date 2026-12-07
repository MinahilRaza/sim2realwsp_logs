HYPOTHESIS: The target pot body is ~1.2x larger (handles 2.8 cm higher, 1.4 cm further out); the policy's descent is feed-forward (ignores height inputs) so the fingertips land on top of the handle loop while still 4–9 cm inboard of the bar, friction stalls the arm, and the gripper never reaches a graspable part of the handle.

Important finding: in training, gate-band states are brief pauses (1–4 steps) immediately before grasp, and many grasps happen at (out, side) ≈ (+4 cm, +5–6 cm) — i.e. over a side post of the handle loop, not over the bar; the hand barely rises afterwards (maxrise 0–2 mm). So the policy's grasp often takes a connecting post (which runs along the 'out' axis, at side ≈ ±4.5 cm), which only works if the fingers straddle along the 'side' axis. I must check the finger straddle axis in the handle frame at training grasp onsets and in the target stall states: if the fingers straddle 'side', the target stall (fingertips sitting on top of the post, 2 cm above it) would be resolved by a small outward slide only if the posts are then between the fingers — the finger gap (~8 cm) vs post spacing (9 cm) matters. This will tell whether the float lets the fingers drop around a post/bar or whether they would ride along the loop top.

```python
def straddle_axis(o, r):
    f1,f2,yh,xh,zh = finger_positions(o, r)
    Hf = handle_frame(o, r)           # rows = out, side, up (world->handle)
    y_h = Hf@yh
    f1h = Hf@(f1 - o[F[f'handle{r}_xpos']]); f2h = Hf@(f2 - o[F[f'handle{r}_xpos']])
    return y_h, f1h, f2h
rows=[]
for e in range(100):
    for r in (0,1):
        if PH_tr[e,:,2+r].any():
            t = PH_tr[e,:,2+r].argmax(); o = O_tr[e,t]
            y_h,f1h,f2h = straddle_axis(o,r); R = rel_in_handle_frame(o,r)
            rows.append((e,r,t,*np.round(np.abs(y_h),2), *np.round(R*1000,0), *np.round(f1h*1000,0), *np.round(f2h*1000,0), round(np.linalg.norm(f1h-f2h)*1000,0)))
dfg = pd.DataFrame(rows, columns=['ep','arm','t','|y.out|','|y.side|','|y.up|','out','side','up','f1o','f1s','f1u','f2o','f2s','f2u','gap'])
print(dfg.describe().round(2).to_string())
print(dfg.head(25).to_string())
# what fraction grasp a post (|side|>25mm & out>15mm) vs bar
post = (dfg.side.abs()>25)&(dfg.out>15); print('post-like grasps', post.mean().round(2), ' bar-like (|out|<20)', (dfg.out.abs()<20).mean().round(2))
print('straddle mostly along side:', (dfg['|y.side|']>0.7).mean().round(2), ' along out:', (dfg['|y.out|']>0.7).mean().round(2))
```