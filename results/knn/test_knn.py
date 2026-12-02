import unittest
import numpy as np,pandas as pd
from knn import pipeline,predict
from random_forest import threshold_for_fpr,metrics,ABLATE
class KNNChecks(unittest.TestCase):
 def setUp(self):
  self.x=pd.DataFrame({'proto':['tcp','udp','tcp','udp'],'service':['-','dns','-','dns'],'state':['FIN']*4,'sttl':[1.,2.,3.,4.],'ct_state_ttl':[4.,3.,2.,1.],'dur':[0.,1.,2.,3.]})
 def test_training_only_preprocessing(self):
  m=pipeline(list(self.x),3,'distance',1).fit(self.x,[0,0,1,1]);enc=m.named_steps['encode'];mean=enc.named_transformers_['num'].mean_.copy()
  other=self.x.copy();other['dur']=10000.;other['proto']='unseen';p=predict(m,other,2)
  np.testing.assert_array_equal(enc.named_transformers_['num'].mean_,mean);self.assertTrue(np.isfinite(p).all())
 def test_removed_fields_cannot_change_Q2(self):
  f=[c for c in self.x if c not in ABLATE];m=pipeline(f,3,'distance',1).fit(self.x[f],[0,0,1,1]);other=self.x.copy();other['sttl']=1e10;other['ct_state_ttl']=-1e10
  np.testing.assert_array_equal(predict(m,self.x),predict(m,other))
 def test_threshold_and_subgroups(self):
  a=np.array([.1]*99+[.9]);t=threshold_for_fpr(a,np.ones(100,bool),.01);self.assertLessEqual((a>t).mean(),.01)
  r=metrics([0,0,1,1,1],np.array([.1,.8,.9,.2,.7]),['Normal','Normal','Analysis','Analysis','DoS'],.5,'Analysis')
  self.assertEqual((r['unseen_recall'],r['seen_recall'],r['fpr']),(.5,1.,.5))
if __name__=='__main__':unittest.main()
