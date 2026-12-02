"""Build a descriptive comparison from saved runs, without refitting or tuning."""
import argparse,json
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).parent
p=argparse.ArgumentParser();p.add_argument('--cnn-output',type=Path,default=ROOT/'cnn_results_20261110');args=p.parse_args()
assert (args.cnn_output/'VERIFIED').exists()
metrics=['unseen_recall','seen_recall','fpr','accuracy','binary_f1','average_precision']
parts=[]
for name,folder in [('RF',ROOT/'final_results'),('KNN',ROOT/'knn_results_20261110'),('CNN-BiLSTM',args.cnn_output)]:
 d=pd.read_csv(folder/'metrics.csv');t=d[d.split=='test']
 s=t.groupby(['family','question'])[metrics].mean().reset_index();s['model']=name;parts.append(s)
svm=pd.read_csv(ROOT.parent/'summarysvm.csv',header=[0,1],index_col=[0,1,2])
records=[]
for (family,question,split),row in svm.iterrows():
 if split=='test':records.append(dict(family=family,question=question,model='SVM',**{m:row[(m,'mean')] for m in metrics}))
parts.append(pd.DataFrame(records));all_results=pd.concat(parts,ignore_index=True)
all_results.to_csv(args.cnn_output/'cross_model_comparison.csv',index=False)
counts={}
for model,d in all_results.groupby('model'):
 a=d[d.question=='Q1'].set_index('family');b=d[d.question=='Q2'].set_index('family')
 delta=b[metrics]-a[metrics]
 counts[model]={'families':len(a),'unseen_increases':int((delta.unseen_recall>1e-10).sum()),'unseen_decreases':int((delta.unseen_recall < -1e-10).sum()),'fpr_increases':int((delta.fpr>1e-10).sum()),'seen_increases':int((delta.seen_recall>1e-10).sum()),'Q1_unseen_range_percent':[float(100*a.unseen_recall.min()),float(100*a.unseen_recall.max())],'test_FPR_range_percent':[float(100*d.fpr.min()),float(100*d.fpr.max())]}
(args.cnn_output/'cross_model_summary.json').write_text(json.dumps(counts,indent=2))
print(json.dumps(counts,indent=2))
print('Descriptive comparison only: different test FPR, preprocessing and Q2 implementations preclude equal-cost superiority claims.')
