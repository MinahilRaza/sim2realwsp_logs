HYPOTHESIS: The target carton is shorter (top about 5.7 cm above its origin instead of 7.5 cm), and the policy's timed, height-blind finger closing during the dive therefore meets the carton's top edge instead of its sides, so the carton is pinched, tipped or gripped too high and lost.

The saved edit is C3, and the R variants are the same gate with an extra hand-roll term, `-k_r * yaxz_lin`, built from a linearised reading of eef_quat; they were never saved. To choose between them I need the actual parameters of R3 and the definitions behind the run-80 table. I will recover d0 and k_r from the R3 weights, print the source of the helper functions I still need, and then test directly on the 20 target episodes whether a roll-corrected depth separates successes from failures better than the plain grip-site depth below the top. If the roll term does not improve the separation, C3 is the better-supported choice because it has one fewer tuned parameter; if it clearly improves it, R3 becomes the candidate.

```python
for fn in ['ep_stats','release_by_group','near_upright_states','yaxz_exact','summarize_cand','dive_base_states','W_copy']:
    if fn in globals() and callable(globals()[fn]):
        try:
            print('=====',fn); print(inspect.getsource(globals()[fn]))
        except Exception as ex:
            print('no source for',fn,ex)
# recover R3 parameters from its weights
kap=250.0
for nm_c,Wc_ in [('C3',C3),('R2',R2),('R3',R3)]:
    co_=Wc_['W0'][229,:]/(kap*stdv)
    nz=np.nonzero(np.abs(co_)>1e-9)[0]
    print(nm_c,'nonzero inputs',list(nz),'coef',np.round(co_[nz],4),'b0',Wc_['b0'][229],'W2[7,190]',Wc_['W2'][7,190],'W1[190,229]',Wc_['W1'][190,229],'b1[190]',Wc_['b1'][190])
print('c0',c0,'grad',grad,'q0',q0, 'TOP_RATIO',TOP_RATIO,'Z_FLOOR',Z_FLOOR)
print('k_r R3 est:', -(R3['W0'][229,52:56]/(kap*stdv[52:56]))/grad, ' R2:', -(R2['W0'][229,52:56]/(kap*stdv[52:56]))/grad)
print(type(sR3), sR3 if not hasattr(sR3,'shape') else sR3.shape, type(CS), type(tab))
```