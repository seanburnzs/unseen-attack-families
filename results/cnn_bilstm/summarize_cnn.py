import argparse,json
from pathlib import Path
import pandas as pd
parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=Path(__file__).parent/'cnn_results_20261110');P=parser.parse_args().output
assert (P/'COMPLETE').exists() and (P/'VERIFIED').exists()
d=pd.read_csv(P/'metrics.csv');t=d[d.split=='test'];assert len(t)==54
s=t.groupby(['family','question'])[['unseen_recall','seen_recall','fpr','binary_f1','average_precision','accuracy','roc_auc','precision','attack_recall']].agg(['mean','std'])
ci=pd.read_csv(P/'paired_intervals.csv').set_index('family')
timing=pd.read_csv(P/'timings.csv')
rows=[]
for f in sorted(t.family.unique()):
 a=s.loc[(f,'Q1')];b=s.loc[(f,'Q2')]
 r={'family':f,'delta_unseen_pp':100*(b['unseen_recall','mean']-a['unseen_recall','mean']),'ci_low_pp':100*ci.loc[f,'ci95_low'],'ci_high_pp':100*ci.loc[f,'ci95_high']}
 for q in ['Q1','Q2']:
  for metric in ['unseen_recall','seen_recall','fpr','binary_f1','average_precision','accuracy','roc_auc','precision','attack_recall']:
   for stat in ['mean','std']:r[q+'_'+metric+'_'+stat]=100*s.loc[(f,q),(metric,stat)]
 rows.append(r)
pd.DataFrame(rows).to_csv(P/'report_metrics_percent.csv',index=False)
summary={'families':rows,'counts':{'unseen_improves':sum(r['delta_unseen_pp']>1e-10 for r in rows),'unseen_declines':sum(r['delta_unseen_pp'] < -1e-10 for r in rows),'unseen_ties':sum(abs(r['delta_unseen_pp'])<=1e-10 for r in rows),'fpr_rises':sum(r['Q2_fpr_mean']>r['Q1_fpr_mean'] for r in rows),'seen_rises':sum(r['Q2_seen_recall_mean']>r['Q1_seen_recall_mean'] for r in rows)},'training':{'fits':len(timing),'total_fit_seconds':timing.fit_seconds.sum(),'epochs_min':int(timing.epochs_run.min()),'epochs_max':int(timing.epochs_run.max()),'best_epoch_min':int(timing.best_epoch.min()),'best_epoch_max':int(timing.best_epoch.max()),'fit_seconds_min':timing.fit_seconds.min(),'fit_seconds_max':timing.fit_seconds.max(),'inference_seconds_min':timing.test_transform_predict_seconds.min(),'inference_seconds_max':timing.test_transform_predict_seconds.max(),'parameters':int(timing.parameters.iloc[0])}}
encoded=json.dumps(summary,indent=2,default=lambda value:value.item())
(P/'report_summary.json').write_text(encoded)
print(encoded)
