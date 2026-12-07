HYPOTHESIS: The target gripper's fingers are weaker and slower. Finger 1, on the handle side, gets blocked by the lever during the approach and is pushed open while holding. The policy estimates its own aperture only from finger 2, so it keeps pushing into the jam and pulls weakly while holding.

The last run showed that variant B (a detector/relay reflex) barely reduces the jam push (ep5 stays at +38..+49 mm, ep7 at +25..+36). It is clearly weaker than A1, the saved input-pathway remap, which turns the ep7 push to -26 mm and ep5 to +21. Since the kernel may have lost state, I will first reload the data and confirm that /work/edited equals /work/best_1 (A1). Then I will build a timeline of gripper command, finger positions and handle distance for matched train and target episodes. That tests a fundamentally different fix: "open the gripper earlier / anticipate the slow fingers" in the gripper-command pathway, instead of A1's change to how the aperture is read. If finger 1 is still opening when contact happens, an earlier open command is a valid alternative. If the fingers are already fully open before contact in the target and the jam happens anyway, the timing fix is refuted and A1's reading-side fix stays the main candidate.

```python
import numpy as np, os
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
Otr, Atr = tr['obs'], tr['actions']; Otg, Atg = tg['obs'], tg['actions']
Wor = {n: load_original(n) for n in NAMES}
Wcur = current_weights()
b1dir = '/work/best_1'
print('edited:', edited(), 'best_1 files:', os.listdir(b1dir))
for n in ['W0','b0']:
    print(n, 'equal best_1:', np.array_equal(Wcur[n], np.load(f'{b1dir}/{n}.npy')))
S = OBS_FIELDS
def tl(O, A, e):
    q = O[e][:, S['gripper_qpos']]; d = np.linalg.norm(O[e][:, S['handle_to_eef_pos']], axis=1)
    hq = O[e][:, 13]; hg = O[e][:, 6]; g = A[e][:, 7]
    t_d5 = np.argmax(d < 0.05) if (d<0.05).any() else -1
    t_turn = np.argmax(np.abs(hq) > 0.3) if (np.abs(hq)>0.3).any() else -1
    t_open = np.argmax(hg > 0.3) if (hg>0.3).any() else -1
    # gripper command sign changes
    sg = np.sign(g); ch = np.where(np.diff(sg)!=0)[0][:6]+1
    return q, d, g, t_d5, t_turn, t_open, ch
for name,O,A,eps in [('TR',Otr,Atr,[5,7,14,16,1,0]),('TG',Otg,Atg,[5,7,14,16,1,0])]:
    for e in eps:
        q,d,g,t5,tt,to,ch = tl(O,A,e)
        print(f"{name} ep{e}: t(d<5cm)={t5} t_turn={tt} t_open={to} grip sign changes at {list(ch)} sign0={np.sign(g[0]):+.0f}")
        ts = [0,10,20,30,40,50,60,80,100,130]
        print('   t   :', ' '.join(f'{t:6d}' for t in ts))
        print('   q1mm:', ' '.join(f'{1000*q[t,0]:6.1f}' for t in ts))
        print('   q2mm:', ' '.join(f'{1000*q[t,1]:6.1f}' for t in ts))
        print('   d cm:', ' '.join(f'{100*d[t]:6.1f}' for t in ts))
        print('   a7  :', ' '.join(f'{g[t]:6.2f}' for t in ts))
```