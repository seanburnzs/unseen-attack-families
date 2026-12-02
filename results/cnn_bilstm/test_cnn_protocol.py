import unittest
import numpy as np
import torch
import pandas as pd
from cnn_bilstm import CBF, focal, preprocessor, feature_grid
from random_forest import threshold_for_fpr, metrics
class ProtocolTests(unittest.TestCase):
 def test_training_only_scaling_and_unknown_categories(self):
  x=pd.DataFrame({'proto':['tcp','udp'],'service':['-','dns'],'state':['FIN','INT'],'sttl':[1.,3.],'ct_state_ttl':[0.,2.],'dur':[0.,10.]})
  p=preprocessor(list(x));p.fit(x);before=p.named_transformers_['num'].data_max_.copy()
  other=x.copy();other['proto']='new';other['dur']=1000.
  y=p.transform(other)
  np.testing.assert_array_equal(before,p.named_transformers_['num'].data_max_)
  self.assertTrue(np.isfinite(y).all());self.assertLessEqual(y.max(),1.)
 def test_Q2_masks_only_requested_slots(self):
  x=np.arange(30,dtype=np.float32).reshape(3,10);original=x.copy()
  a=feature_grid(x,'Q1',[2,5],8).reshape(3,-1);b=feature_grid(x,'Q2',[2,5],8).reshape(3,-1)
  np.testing.assert_array_equal(x,original)
  np.testing.assert_array_equal(b[:,[2,5]],0)
  keep=[i for i in range(64) if i not in [2,5]]
  np.testing.assert_array_equal(a[:,keep],b[:,keep])
 def test_threshold_ties_do_not_exceed_budget(self):
  p=np.array([.1]*99+[.9]);t=threshold_for_fpr(p,np.ones(100,bool),.01)
  self.assertLessEqual(float((p>t).mean()),.01)
 def test_subgroup_denominators(self):
  r=metrics([0,0,1,1,1],np.array([.1,.8,.9,.2,.7]),['Normal','Normal','Fuzzers','Fuzzers','DoS'],.5,'Fuzzers')
  self.assertEqual((r['unseen_recall'],r['seen_recall'],r['fpr']),(.5,1,.5))
 def test_focal_stable_and_gradients(self):
  z=torch.tensor([-100.,100.,0.,0.],requires_grad=True);y=torch.tensor([0.,1.,0.,1.]);v=focal(z,y);v.backward()
  self.assertTrue(torch.isfinite(v));self.assertTrue(torch.isfinite(z.grad).all())
 def test_shape_and_checkpoint(self):
  torch.set_num_threads(2);torch.manual_seed(42);m=CBF().eval();x=torch.randn(3,1,14,14)
  with torch.no_grad():a=m(x)
  self.assertEqual(tuple(a.shape),(3,))
  n=CBF().eval();n.load_state_dict(m.state_dict())
  with torch.no_grad():self.assertTrue(torch.equal(a,n(x)))
if __name__=='__main__':unittest.main()
