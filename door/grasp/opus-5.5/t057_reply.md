HYPOTHESIS: The target failures come from the weaker fingers through two misread states. Deep jams (finger 1 pinned, ep5, plus delays in ep7, ep9 and ep16) occur in 3 of 20 target episodes against 0 of 100 in training. The one-sided hold (ep1) sags. The shallow fully-open jam (ep14) is a pre-existing policy failure, the cause of all 6 training failures.

The classification is clean. Every training failure (ep9, 11, 34, 49, 56, 78) is a shallow jam: fingers fully open, lever beside finger 1 at local y 0.031-0.040, d about 4 cm. Target ep14 is the same type. Deep jams (≥ 20 steps with finger 1 below 25 mm while finger 2 is open) never occur in training but do in target ep5, ep7 and ep9 (shorter in ep6 and ep16), so they are the target-specific mode. The ep1 sag is target-specific too. A1 addresses both target-specific modes, and the expected ceiling is roughly the training success rate (about 94%). For a fundamentally different comparison, I will build an output-strength edit, C. C reduces the arm's lateral (gripper-y) push by a factor k, justified by the finger's lower resisting force. It is implemented as a minimum-norm projection on the joint-action rows of W2/b2 along the joint direction that produces local-y motion. First I will measure how lateral the pull and turn directions are, since C would also weaken those. Then I will compare C (k = 0.7) and A1+C with A1 on jam pushes, stall counts and phase efforts. If C noticeably reduces turn/pull effort, or relieves deep jams less than A1, it is the inferior fix.

```python
print('Jt shape', Jt.shape, '| u_pull', np.round(u_pull,3), 'u_turn', np.round(u_turn,3))
# average gripper lateral axis (local y in world) over approach states near the handle
Ry = []
for e in range(100):
    for t in range(30, 90, 5):
        if ph_tr[e,t]==0 and np.linalg.norm(Otr[e,t,h2e])<0.06:
            Ry.append(Rot.from_quat(Otr[e,t,qs]).as_matrix()[:,1])
y_w = np.mean(Ry,0); y_w/=np.linalg.norm(y_w)
print('lateral world axis y_w', np.round(y_w,3), ' spread (mean cos to y_w):', np.round(np.mean(np.array(Ry)@y_w),4))
print('|cos| of pull dir with y_w: %.3f, turn dir: %.3f' % (abs(u_pull@y_w)/np.linalg.norm(u_pull), abs(u_turn@y_w)/np.linalg.norm(u_turn)))
g_ = Jt @ y_w                     # lateral push per unit action = 0.05*g.a
def build_C(k, W=Wor):
    Wd = {kk: v.copy() for kk, v in W.items()}
    Pm = np.eye(7) - (1-k)*np.outer(g_, g_)/(g_@g_)
    Wd['W2'] = W['W2'].copy(); Wd['W2'][:7] = Pm @ W['W2'][:7]
    Wd['b2'] = W['b2'].copy(); Wd['b2'][:7] = Pm @ W['b2'][:7]
    return Wd
W_C = build_C(0.7); W_A1C = build_C(0.7, W_A1)
for lab, Wd_ in [('orig', Wor), ('A1', W_A1), ('C0.7', W_C), ('A1+C0.7', W_A1C)]:
    jam_report(Wd_, f'{lab:8s}')
for lab, Wd_ in [('C0.7', W_C), ('A1+C0.7', W_A1C)]:
    sc_ = {}
    St_ = np.array([Otg[e,t] for e,t in zip(d_tg.ep, d_tg.t)]); lat_ = cmd_local_batch(St_, act(St_, Wd_))[:,1]
    print(f'{lab}: stall-regime (lat>30) deep band {(lat_[d_tg.q1.values<25]>30).sum()}/342, shallow {(lat_[d_tg.q1.values>=25]>30).sum()}/99')
    for nm_, Ob_, ph_ in [('train', Otr, ph_tr), ('target', Otg, ph_tg)]:
        print('   ', nm_, phase_metrics(Ob_, ph_, Wd_))
```