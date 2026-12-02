"""Independent recomputation from saved scores; checks all expected final fits."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import torch
from cnn_bilstm import CBF, predict, feature_grid, preprocessor
from sklearn.metrics import roc_auc_score,precision_score,recall_score
from random_forest import load_data,metrics,threshold_for_fpr,paired_interval,sha256
ROOT=Path(__file__).parent
parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=ROOT/'cnn_results_20261110');OUT=parser.parse_args().output
manifest,data,meta=load_data(ROOT/'data')
run=json.loads((OUT/'run.json').read_text())
assert sha256(OUT/'cnn_bilstm.py')==run['script_sha256']
assert sha256(OUT/'random_forest.py')==run['helper_sha256']
assert sha256(ROOT/'cnn_bilstm.py')==run['script_sha256']
assert sha256(ROOT/'random_forest.py')==run['helper_sha256']
assert sha256(ROOT/'data/manifest.json')==run['manifest_sha256']
assert (OUT/'COMPLETE').exists(),'Run not complete'
expected={(f,q,s) for f in manifest['families'] for q in ['Q1','Q2'] for s in [42,43,44]}
df=pd.read_csv(OUT/'metrics.csv');test=df[df.split=='test']
assert set(zip(test.family,test.question,test.seed))==expected
assert len(test)==54 and len(df)==108
validation=df[df.split=='validation'];assert len(validation)==54
assert set(zip(validation.family,validation.question,validation.seed))==expected
assert len(list(OUT.glob('*/*/complete.json')))==54
intervals=pd.read_csv(OUT/'paired_intervals.csv').set_index('family')
torch.set_num_threads(4)
device=run['args']['device']
for family in manifest['families']:
 vm=meta['validation'][meta['validation'].attack_cat.ne(family)]
 va=data['validation'].loc[vm.index]
 paired={'Q1':[],'Q2':[]}
 pre=joblib.load(OUT/family/'preprocessor.joblib');info=json.loads((OUT/family/'features.json').read_text())
 tr=data['train'].loc[meta['train'].attack_cat.ne(family)]
 rebuilt=preprocessor(manifest['features']).fit(tr[manifest['features']])
 assert pre.get_feature_names_out().tolist()==rebuilt.get_feature_names_out().tolist()==info['encoded_names']
 assert info['train_rows']==len(tr) and info['validation_rows']==len(va)
 np.testing.assert_array_equal(pre.named_transformers_['num'].data_min_,rebuilt.named_transformers_['num'].data_min_)
 np.testing.assert_array_equal(pre.named_transformers_['num'].data_max_,rebuilt.named_transformers_['num'].data_max_)
 assert [info['encoded_names'][i] for i in info['zeroed_Q2_indices']]==['num__sttl','num__ct_state_ttl']
 encoded_test=pre.transform(data['test'][manifest['features']]).astype('float32')
 for question in ['Q1','Q2']:
  for seed in [42,43,44]:
   d=OUT/family/f'{question}_{seed}'
   with np.load(d/'validation.npz') as a:
    assert np.array_equal(a['source_id'],vm.source_id)
    threshold=threshold_for_fpr(a['score'],vm.attack_cat.eq('Normal'),.01)
    assert (a['score'][vm.attack_cat.eq('Normal')]>threshold).mean()<=.01
    saved_val=validation[(validation.family==family)&(validation.question==question)&(validation.seed==seed)].iloc[0]
    for k,v in metrics(va.label,a['score'],vm.attack_cat,threshold,family).items():
     if v is not None:assert np.isclose(v,saved_val[k],atol=1e-12,rtol=0),(family,question,seed,'validation',k)
   with np.load(d/'predictions.npz') as a:
    assert np.array_equal(a['source_id'],meta['test'].source_id)
    assert np.array_equal(a['prediction'],a['score']>threshold)
    assert np.isfinite(a['score']).all()
    row=metrics(data['test'].label,a['score'],meta['test'].attack_cat,threshold,family)
    row.update(roc_auc=roc_auc_score(data['test'].label,a['score']),precision=precision_score(data['test'].label,a['prediction'],zero_division=0),attack_recall=recall_score(data['test'].label,a['prediction']))
    saved=test[(test.family==family)&(test.question==question)&(test.seed==seed)].iloc[0]
    for k,v in row.items():
     if v is not None:assert np.isclose(v,saved[k],atol=1e-12,rtol=0),(family,question,seed,k)
    paired[question].append(a['prediction'].copy())
    saved_scores=a['score'].copy()
   curve=pd.read_csv(d/'learning_curve.csv');record=json.loads((d/'complete.json').read_text())
   chosen=curve.sort_values(['validation_seen_recall','validation_bce'],ascending=[False,True]).iloc[0]
   assert int(chosen.epoch)==record['training']['best_epoch']
   assert np.isclose(saved_val.seen_recall,chosen.validation_seen_recall,atol=1e-12,rtol=0),(family,question,seed,'best validation recall not restored')
   assert np.isclose(saved_val.threshold,chosen.threshold,atol=1e-12,rtol=0),(family,question,seed,'best validation threshold not restored')
   assert 1<=len(curve)<=50
   assert (d/'model.pt').stat().st_size>0
   m=CBF().to(device);m.load_state_dict(torch.load(d/'model.pt',weights_only=True))
   x=torch.from_numpy(feature_grid(encoded_test,question,info['zeroed_Q2_indices'],info['side'])).to(device)
   p=predict(m,x,run['args']['batch'])
   assert np.allclose(p,saved_scores,atol=1e-5,rtol=0),(family,question,seed,'checkpoint mismatch',float(np.max(abs(p-saved_scores))))
   del m,x
 interval=paired_interval(meta['test'],paired['Q1'],paired['Q2'],family)
 for k in ['difference','ci95_low','ci95_high']:assert np.isclose(interval[k],intervals.loc[family,k],atol=1e-12,rtol=0)
print('PASS: 54 fits; 108 metric rows; calibration budgets; row identity; saved predictions; checkpoint selection; nine paired intervals; code/data hashes')
print('PASS: all 54 checkpoints reproduce every recorded test score within 1e-5; all nine preprocessors match training-only refits')
(OUT/'VERIFIED').write_text(pd.Timestamp.now(tz='UTC').isoformat())
