import unittest
from tools.wandb_metrics import event_metrics
class WandbMetricNamesTests(unittest.TestCase):
    def test_dp_noise_mse_alias_not_published_twice(self):
        self.assertEqual(event_metrics(dict(kind='train',global_step=20,unix_s=1,epoch=1,loss=.2,mse=.2,learning_rate=.001,gradient_norm=.3)),dict(global_step=20,**{'train/loss':.2,'train/epoch':1,'train/learning_rate':.001,'train/gradient_norm':.3}))
    def test_epoch_only_publishes_time_in_train_group(self):
        self.assertEqual(event_metrics(dict(kind='epoch_train',global_step=20,epoch=1,loss=.2,mse=.2,samples=128,wall_seconds=5)),{'global_step':20,'train/epoch_seconds':5})
    def test_subset_validation_uses_requested_val_name(self):
        self.assertEqual(event_metrics(dict(kind='val_subset',global_step=20,epoch=15,loss=.2,mse=.2,samples=512,wall_seconds=2)),{'global_step':20,'val/loss':.2,'val/seconds':2})
