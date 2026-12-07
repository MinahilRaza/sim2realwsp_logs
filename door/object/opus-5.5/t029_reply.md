HYPOTHESIS: Lower gripper–handle friction in the target. While the policy presses the lever down, the hand slides radially along the lever toward and past its tip (13.5–15 cm vs the 12.7 cm lever length) instead of staying on it. The fingers partly close, which the network reads (via gripper_qpos) as a cue to push outward along the lever instead of inward, finishing the slip. The handle stalls at ~0.9–1.0 rad.

The policy does servo on the hand–handle offset (positive diagonal task-space stiffness, e.g. radial 5–9 and axial 2–2.7 mm/step per cm). But its large inward radial push in training (−13 to −17) is gated by finger opening: the gripper_qpos swap alone flipped the target radial force from +2.4 to −16.3. I need to understand that gate, and whether the finger closing is driven by the policy's gripper commands or by the lever slipping. I'll compare finger-opening changes during contact against the recent fraction of a7 > 0 in both environments, binned by current finger opening. I'll also look at the distribution of finger opening while turning across all 100 training episodes. If fingers in the target close even with balanced a7 signs, the lever slipping drives the closure, and the fix should make the policy keep pushing inward despite it (the gripper_qpos read-out); if closure follows a7, it's the gripper command.

```python
for name,O,A,E in [('tr',O_tr,A_tr,range(100)),('tg',O_tg,A_tg,range(20))]:
    rows=[]
    for e in E:
        hq=O[e,:,13]; d=np.linalg.norm(O[e,:,10:13],axis=1); f=O[e,:,60]
        sp=(A[e,:,7]>0).astype(float); frac=np.convolve(sp,np.ones(5)/5,mode='full')[:500]
        for t in range(5,498):
            if 0.1<hq[t]<1.4 and d[t]<0.06 and O[e,t,6]<0.05:
                rows.append([f[t],frac[t],f[t+1]-f[t]])
    R=np.array(rows)
    print(name,'n',len(R),'finger opening pct 10/50/90:',np.percentile(R[:,0],[10,50,90]).round(4))
    for lo,hi in [(0,0.015),(0.015,0.025),(0.025,0.033),(0.033,0.045)]:
        m=(R[:,0]>=lo)&(R[:,0]<hi)
        if m.sum()<20: continue
        s=[]
        for fl,fh in [(0,0.3),(0.3,0.7),(0.7,1.01)]:
            mm=m&(R[:,1]>=fl)&(R[:,1]<fh); s.append('frac+ %.1f-%.1f: n %4d dfing %+.5f'%(fl,fh,mm.sum(),R[mm,2].mean() if mm.sum() else np.nan))
        print('  fing [%.3f,%.3f)'%(lo,hi),' | '.join(s))
```