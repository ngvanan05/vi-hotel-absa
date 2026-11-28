"""Bước a (ghép có kiểm OOF): với mỗi nhãn, trong các bản có cùng F1 public cao nhất, chọn bản có F1 OOF cao nhất. Chạy từ gốc repo."""
import sys, numpy as np, pandas as pd
sys.path.insert(0,'llm_thuc/v19'); sys.path.insert(0,'.')
from scipy.special import expit, logit
import final_v22 as F
from final_v19 import GROUPS, group
from absa_utils import COLS
from src.data import labels, load_folds, load_train
from src.threshold import nested_binary
df=load_train(); Y=labels(df).astype(int); fo=load_folds(df); ft=pd.read_csv('llm_thuc/v19/folds.csv')['fold'].values
O='llm_thuc/v19/outputs'
def P(wb,gw=None):
    Po=0
    for name,(w,tags) in GROUPS.items():
        w=(gw or {}).get(name,w)
        if w: Po=Po+w*group(tags,O,O,ft,len(Y))[0]
    return (1-wb)*Po+wb*np.load('runs_nho/ens_19/oof.npy')
def nest(Pr,ck=1.0,kk=1.0):
    pr=np.zeros_like(Y)
    for k in range(5):
        th=F.tune(Pr[ft!=k],Y[ft!=k],ck,kk); pr[ft==k]=Pr[ft==k]>=th
    return pr
B21=np.load('runs_nho/ens_19/oof.npy').astype(float)
run=lambda r,ck=1.0,kk=1.0: nested_binary(np.load(f'runs_nho/{r}/oof.npy').astype(float),Y,fo,ck,kk).astype(int)
L=lambda p: logit(np.clip(p,1e-6,1-1e-6)); q=np.zeros_like(B21)
for k in range(5):
    d=np.load(f'dl_tmp/thuc/thuc_f{k}.npz'); q[d['va']]=d['oof']
lq=L(q)
q35={'qwen3':0,'qwen35':1,'xlmr_la':0}
S={ # tên: (thư mục bản nộp, dự đoán OOF)
 'A':('v21x_04_b40_k100',lambda: nest(P(.4))),
 'B':('v21x_07_b40_k85',lambda: nest(P(.4),.85)),
 'C':('v21w_02_q35',lambda: nest(P(0,q35))),
 'C2':('v21w_07_q35_kh127',lambda: nest(P(0,q35),1.0,1.27)),
 'D':('30_ens12_Xavg_che07_khen127',lambda: run('ens_19',.7,1.27)),
 'D2':('v21v_06_b21_kh15_k50',lambda: run('ens_19',.5,1.5)),
 'D3':('v21v_05_b21_plain',lambda: run('ens_19')),
 'D4':('21_ens12_Xavg_che07',lambda: run('ens_19',.7)),
 'E':('50_ens21_thucq35x5_a07_che07',lambda: nested_binary(expit(0.3*L(B21)+0.7*(lq-lq.mean(0))/lq.std(0)),Y,fo,0.7).astype(int)),
 'W73':('v21w_06_b40_kh115',lambda: nest(P(.4),1.0,1.15)),
 'W75':('v21w_05_b40_kh127_k70',lambda: nest(P(.4),.7,1.27)),
 'X81':('v21v_04_xlmr_synthABD',lambda: run('xlmr_large_la_e15_aug_synthABD_w')),
 'X82':('v21v_03_xlmr_aq2',lambda: run('xlmr_large_aq2_e5_aug_w')),
 'X85':('v21v_02_xlmr_clause',lambda: run('xlmr_large_la_e10_clause_avg2')),
 'Y62':('v21y_03_b45',lambda: nest(P(.45))),
 'Y65':('v21y_02_b35',lambda: nest(P(.35))),
 'Y67':('v21y_01_b30',lambda: nest(P(.3))),
 'Q3':('v21w_03_q3',lambda: nest(P(0,{'qwen3':1,'qwen35':0,'xlmr_la':0}))),
}
# nhãn: (nguồn #80 đang dùng, các nguồn có cùng F1 public cao nhất)
T={'nhan_vien_khen':('D',['D','W73','X82','D2','X85']),'sach_se_che':('D',['D','D3','D2','D4']),
   'an_uong_khen':('D',['D','C2','X81','D2']),'an_uong_che':('D',['D','W75','D2','D4']),
   'tien_nghi_khen':('E',['E','C2']),'tien_nghi_che':('B',['B','W75','Y62','Y65','Y67','Q3']),'vi_tri_che':('C',['C','C2'])}
need=sorted({k for _,v in T.values() for k in v}|{'A'}); pred={k:S[k][1]() for k in need}
f=lambda y,p: 2*(y&p).sum()/max(y.sum()+p.sum(),1)
pick={}
for c,(cur,cands) in T.items():
    j=COLS.index(c); sc={k:f(Y[:,j],pred[k][:,j]) for k in cands}; b=max(sc,key=sc.get); pick[c]=b
    print(f"{c:15s} đang dùng {cur} OOF {sc[cur]:.4f} → tốt nhất {b} ({S[b][0]}) OOF {sc[b]:.4f}  [A: {f(Y[:,j],pred['A'][:,j]):.4f}]")
main=[i for i,c in enumerate(COLS) if not c.endswith('_nhac')]
def tot(choice):
    s=0
    for i in main:
        c=COLS[i]; k=choice.get(c,'A'); s+=f(Y[:,i],pred[k][:,i])
    return s/len(main)
cur={c:v[0] for c,v in T.items()}
print(f"OOF #80 ≈ {tot(cur):.4f} | OOF bản bước a ≈ {tot(pick):.4f} | OOF A = {tot({}):.4f}")
print('PICK', ' '.join(f"{c}={S[k][0]}" for c,k in pick.items() if k!=cur[c]))
