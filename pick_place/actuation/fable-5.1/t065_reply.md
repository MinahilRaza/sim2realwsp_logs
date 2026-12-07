HYPOTHESIS: the target environment delays all actions by 2 steps and roughly halves the arm stiffness; the policy reads the task phase/gripper timing from joint-velocity patterns, so the 0.72× velocities make it close prematurely; rescaling the velocity input columns of W0 by 1/0.72 restores in-distribution readings and training-like close timing.

The damping check shows the policy uses velocity as damping on the fine-positioning joints 0, 2, 4 (negative sensitivity in 83–99% of approach states) and as a "keep going" cue on the saturated descent joints, so reading 1.39× velocity should smooth fine positioning rather than destabilise it. Edit 1 is saved (W0 velocity columns ×1.389) and copied to /work/best_1. Now I run robustness checks of the saved edit on all recorded states: (a) spurious releases — count episodes in which the edited policy would output a7<0 for ≥3 consecutive steps while holding/carrying (should stay at the original policy's level), (b) sign changes of saturated joint commands during transit (should be rare), (c) per-episode action agreement in the successful target episodes. A clean result confirms the edit only moves the close timing; many new spurious openings would mean the edit is too strong.

```python
Wc=current_weights()
def spurious_open(o,a,ph,W_,lab):
    p7=pre7(o,W_); cnt_new=0; cnt_rec=0
    for e in range(o.shape[0]):
        m=(lab[e]==2)|(lab[e]==3)
        if m.sum()==0: continue
        s_new=np.clip(p7[e],-1,1)[m]<0; s_rec=a[e,:,7][m]<0
        def run3(s): return np.any(np.convolve(s.astype(int),np.ones(3,int),'valid')==3)
        cnt_new+=run3(s_new); cnt_rec+=run3(s_rec)
    return cnt_rec,cnt_new
print('episodes with >=3 consecutive open commands during hold/carry (recorded, edited): train', spurious_open(tr['obs'],tr['actions'],tr['phases'],Wc,lab_tr), ' target', spurious_open(tg['obs'],tg['actions'],tg['phases'],Wc,lab_tg))
# sign changes of saturated joint commands in transit
for name,o,a,lab in [('train',tr['obs'],tr['actions'],lab_tr),('target',tg['obs'],tg['actions'],lab_tg)]:
    A1=dact(o,Wc); m=(lab==0); sat=np.abs(a[m][:,:7])>0.99
    flip=(np.sign(A1[m][:,:7])!=np.sign(a[m][:,:7]))&sat
    print(name,'transit: frac of saturated joint commands whose sign flips under edit:', np.round(flip.sum()/sat.sum(),4), ' mean |da| on saturated:', np.round(np.abs(A1[m][:,:7]-a[m][:,:7])[sat].mean(),3))
# per-episode agreement in successful target episodes (hold+carry phases)
A1=dact(tg['obs'],Wc)
for e in range(20):
    m=(lab_tg[e]==2)|(lab_tg[e]==3)
    if m.sum()==0: continue
    print(f'target ep {e} succ {int(tg["success"][e])}: hold/carry steps {m.sum()}, mean|da| joints {np.abs(A1[e][m][:,:7]-tg["actions"][e][m][:,:7]).mean():.3f}, a7 sign agreement {np.mean(np.sign(A1[e][m][:,7])==np.sign(tg["actions"][e][m][:,7])):.3f}')
```