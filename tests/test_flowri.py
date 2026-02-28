import unittest

import torch
import torch.nn as nn

import setting
from diff_models import diff_models
from main_model import DiffRI


def _make_config():
    return {
        "train": {"epochs": 1, "batch_size": 2, "lr": 5e-4},
        "diffusion": {
            "layers": 1,
            "channels": 8,
            "nheads": 1,
            "diffusion_embedding_dim": 16,
            "beta_start": 0.0001,
            "beta_end": 0.1,
            "num_steps": 8,
            "schedule": "linear",
        },
        "model": {
            "is_unconditional": 0,
            "timeemb": 16,
            "featureemb": 8,
            "target_strategy": "customed",
            "sampling": "FLOW",
            "schedule": "uniform",
            "sample_step": 4,
            "flow_steps": 4,
            "flow_solver": "heun",
            "flow_edge_mode": "deterministic",
            "time_steps": 20,
            "number_series": 3,
            "feature_layer": "sum",
            "mode": "imputation",
        },
        "exp_set": {"no-reg": True, "network_density": 0.5, "seed": 1, "num_node": 3},
    }


class _FailRelation(nn.Module):
    def forward(self, *_args, **_kwargs):
        raise AssertionError("relation network should not be called when fixed_edges is provided")


class FlowRITests(unittest.TestCase):
    def test_flow_sampling_preserves_conditioned_values(self):
        torch.manual_seed(0)
        config = _make_config()
        model = DiffRI(config, "cpu", target_dim=3, density=0.5)

        bsz, num_node, seq_len = 2, 3, 20
        observed_data = torch.randn(bsz, num_node, seq_len)
        cond_mask = torch.ones(bsz, num_node, seq_len)
        target_mask = torch.zeros(bsz, num_node, seq_len)
        target_list = torch.tensor([1, 2], dtype=torch.long)

        cond_mask[0, 1, :3] = 0
        cond_mask[1, 2, 3:] = 0
        target_mask[0, 1, :3] = 1
        target_mask[1, 2, 3:] = 1

        observed_tp = torch.arange(seq_len).repeat(bsz, 1).float()
        side_info = model.get_side_info(observed_tp, cond_mask)

        setting.init(num_node)
        samples = model.impute(
            observed_data,
            cond_mask=cond_mask,
            target_mask=target_mask,
            side_info=side_info,
            n_samples=1,
            target_list=target_list,
        )

        self.assertEqual(samples.shape, (bsz, 1, num_node, seq_len))
        cond_bool = cond_mask.bool()
        self.assertTrue(
            torch.allclose(samples[:, 0][cond_bool], observed_data[cond_bool], atol=1e-5, rtol=1e-5)
        )

    def test_forward_uses_fixed_edges_without_relation_call(self):
        torch.manual_seed(0)
        config = _make_config()
        model = diff_models(config, inputdim=2)
        model.relation = _FailRelation()

        bsz, num_node, seq_len = 2, 3, 20
        x = torch.randn(bsz, 2, num_node, seq_len)
        side_dim = config["model"]["timeemb"] + config["model"]["featureemb"] + 1
        cond_info = torch.randn(bsz, side_dim, num_node, seq_len)
        diffusion_step = torch.zeros(bsz, dtype=torch.long)
        target_list = torch.tensor([0, 2], dtype=torch.long)
        fixed_edges = torch.ones(bsz, num_node)

        setting.init(num_node)
        predicted, reg_loss = model(
            x,
            cond_info,
            diffusion_step,
            target_list,
            epoch_no=0,
            fixed_edges=fixed_edges,
            record_edges=False,
        )

        self.assertEqual(predicted.shape, (bsz, 1, seq_len))
        self.assertEqual(reg_loss.shape[0], bsz)

    def test_infer_edges_deterministic_mode_is_stable(self):
        torch.manual_seed(0)
        config = _make_config()
        model = diff_models(config, inputdim=2)

        bsz, num_node, seq_len = 2, 3, 20
        x = torch.randn(bsz, 2, num_node, seq_len)
        target_list = torch.tensor([0, 1], dtype=torch.long)

        edges_1, _ = model.infer_edges(
            x, target_list=target_list, epoch_no=None, record_edges=False, edge_mode="deterministic"
        )
        edges_2, _ = model.infer_edges(
            x, target_list=target_list, epoch_no=None, record_edges=False, edge_mode="deterministic"
        )
        self.assertTrue(torch.allclose(edges_1, edges_2, atol=1e-7, rtol=0.0))

    def test_flow_mean_one_step_preserves_conditioned_values(self):
        torch.manual_seed(0)
        config = _make_config()
        config["model"]["flow_mean_mode"] = True
        config["model"]["flow_sampler"] = "mean_one_step"
        config["model"]["flow_mean_fd_eps"] = 0.1
        model = DiffRI(config, "cpu", target_dim=3, density=0.5)

        bsz, num_node, seq_len = 2, 3, 20
        observed_data = torch.randn(bsz, num_node, seq_len)
        cond_mask = torch.ones(bsz, num_node, seq_len)
        target_mask = torch.zeros(bsz, num_node, seq_len)
        target_list = torch.tensor([0, 2], dtype=torch.long)

        cond_mask[0, 0, :4] = 0
        cond_mask[1, 2, 5:] = 0
        target_mask[0, 0, :4] = 1
        target_mask[1, 2, 5:] = 1

        observed_tp = torch.arange(seq_len).repeat(bsz, 1).float()
        side_info = model.get_side_info(observed_tp, cond_mask)

        setting.init(num_node)
        samples = model.impute(
            observed_data,
            cond_mask=cond_mask,
            target_mask=target_mask,
            side_info=side_info,
            n_samples=1,
            target_list=target_list,
        )
        cond_bool = cond_mask.bool()
        self.assertTrue(
            torch.allclose(samples[:, 0][cond_bool], observed_data[cond_bool], atol=1e-5, rtol=1e-5)
        )


if __name__ == "__main__":
    unittest.main()
