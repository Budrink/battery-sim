import unittest

import numpy as np

from battery_models.surrogate_proposals import propose


class SurrogateProposalTests(unittest.TestCase):
    def test_real_score_training_bounded_novel_proposal(self):
        x=np.array([[-2.,7.],[-1.,7.],[0.,7.],[.5,7.],[2.,7.]])
        scores=(x[:,0]-.7)**2+.1
        point,meta=propose(x,scores,[-2.,7.],[2.,7.],[0],np.random.default_rng(37))
        self.assertTrue(-2.<=point[0]<=2.)
        self.assertEqual(point[1],7.)
        self.assertGreater(min(abs(point[0]-x[:,0])),1e-7)
        self.assertTrue(np.isfinite(meta['predicted_score']))
        self.assertGreaterEqual(meta['log_score_std'],0.)
        self.assertLess((point[0]-.7)**2+.1,min(scores))

    def test_sensitivity_metric_limits_physical_move(self):
        x=np.array([[-2.,7.],[-1.,7.],[0.,7.],[.5,7.],[2.,7.]])
        scores=(x[:,0]-.7)**2+.1
        point,meta=propose(x,scores,[-2.,7.],[2.,7.],[0],np.random.default_rng(37),
                           metric_scales=[.01],descent=[1.],radius=.5)
        self.assertLess(abs(point[0]-.5),.1)
        self.assertEqual(point[1],7.)
        self.assertTrue(meta['sensitivity_metric'])


if __name__=='__main__':
    unittest.main()
