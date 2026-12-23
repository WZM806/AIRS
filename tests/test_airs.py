import unittest

import torch

from sam3.model.airs import (
    AIRSModule,
    DenseGAT,
    PrototypeMemory,
    scale_delta_consistency_loss,
)


class TestAIRSModule(unittest.TestCase):
    def test_scale_delta_consistency_is_directional_and_differentiable(self):
        core = torch.randn(2, 8, 5, 7, requires_grad=True)
        aligned = (2.0 * core).detach().requires_grad_(True)
        opposite = (-core).detach().requires_grad_(True)
        aligned_loss = scale_delta_consistency_loss(core, [aligned])
        opposite_loss = scale_delta_consistency_loss(core, [opposite])
        self.assertLess(aligned_loss.item(), 1.0e-5)
        self.assertGreater(opposite_loss.item(), 1.9)
        opposite_loss.backward()
        self.assertIsNone(core.grad)
        self.assertIsNotNone(opposite.grad)

    def test_scale_consistency_reaches_every_existing_scale_adapter(self):
        module = AIRSModule(
            dim=32,
            graph_size=4,
            graph_heads=4,
            memory_size=8,
            num_fpn_scales=3,
            scale_delta_consistency_enabled=True,
        )
        module.train()
        fpn = [
            torch.randn(1, 32, 16, 16),
            torch.randn(1, 32, 8, 8),
            torch.randn(1, 32, 4, 4),
        ]
        _, out = module(fpn)
        loss = out["losses"]["loss_airs_scale_consistency"]
        self.assertTrue(torch.isfinite(loss).item())
        self.assertGreater(loss.item(), 0.0)
        loss.backward()
        for adapter in module.scale_delta_adapters:
            self.assertIsNotNone(adapter.weight.grad)
            self.assertGreater(adapter.weight.grad.abs().sum().item(), 0.0)

        module.eval()
        with torch.no_grad():
            _, eval_out = module(fpn)
        self.assertEqual(
            eval_out["losses"]["loss_airs_scale_consistency"].item(), 0.0
        )

    def test_forward_shapes_and_losses_are_finite(self):
        module = AIRSModule(
            dim=32,
            graph_size=4,
            graph_heads=4,
            memory_size=8,
            num_fpn_scales=2,
        )
        fpn = [
            torch.randn(2, 32, 16, 16),
            torch.randn(2, 32, 8, 8),
        ]
        masks = [
            torch.randint(0, 2, (3, 32, 32), dtype=torch.bool),
            torch.randint(0, 2, (2, 32, 32), dtype=torch.bool),
        ]

        enhanced_fpn, out = module(fpn, proposal_masks=masks, return_debug=True)

        self.assertEqual(len(enhanced_fpn), len(fpn))
        self.assertEqual(enhanced_fpn[-1].shape, fpn[-1].shape)
        self.assertIn("graph_adjacency", out)
        for loss in out["losses"].values():
            self.assertTrue(torch.isfinite(loss).item())

    def test_prototype_memory_topk(self):
        memory = PrototypeMemory(dim=16, num_prototypes=6, topk=3, map_size=5)
        out = memory(torch.randn(4, 16))
        self.assertEqual(out["prototype_vector"].shape, (4, 16))
        self.assertEqual(out["prototype_map"].shape, (4, 1, 5, 5))
        self.assertEqual(out["indices"].shape, (4, 3))
        self.assertTrue(torch.isfinite(out["loss_memory"]).item())

    def test_dense_gat_adjacency_has_self_edges(self):
        gat = DenseGAT(dim=16, num_heads=4, num_layers=1)
        tokens = torch.randn(2, 9, 16)
        adjacency = gat.build_adjacency(tokens, (3, 3))
        diag = torch.diagonal(adjacency, dim1=-2, dim2=-1)
        self.assertTrue(diag.all().item())

    def test_nonparametric_memory_has_no_trainable_bank_parameters(self):
        memory = PrototypeMemory(
            dim=32,
            num_prototypes=6,
            topk=3,
            map_size=5,
            mode="nonparametric_frozen",
        )
        parameter_names = {name for name, _ in memory.named_parameters()}
        buffer_names = {name for name, _ in memory.named_buffers()}
        self.assertNotIn("prototype_keys", parameter_names)
        self.assertNotIn("prototype_maps", parameter_names)
        self.assertIn("prototype_keys", buffer_names)
        self.assertIn("prototype_maps", buffer_names)

    def test_learnable_bank_checkpoint_loads_into_nonparametric_bank(self):
        learned = PrototypeMemory(
            dim=16, num_prototypes=6, topk=3, map_size=5, mode="learnable"
        )
        frozen = PrototypeMemory(
            dim=16,
            num_prototypes=6,
            topk=3,
            map_size=5,
            mode="nonparametric_frozen",
        )
        frozen.load_state_dict(learned.state_dict(), strict=True)
        self.assertTrue(torch.equal(frozen.prototype_keys, learned.prototype_keys))
        self.assertTrue(torch.equal(frozen.prototype_maps, learned.prototype_maps))

    def test_dbscan_is_deterministic_and_preserves_noise_as_singletons(self):
        module = AIRSModule(
            dim=32,
            graph_heads=4,
            num_fpn_scales=1,
            use_dbscan=True,
            dbscan_eps=0.05,
            dbscan_min_samples=2,
        )
        tokens = torch.tensor(
            [
                [1.0, 0.0] + [0.0] * 30,
                [0.999, 0.01] + [0.0] * 30,
                [0.0, 1.0] + [0.0] * 30,
            ]
        )
        labels_a = module._dbscan_labels(tokens)
        labels_b = module._dbscan_labels(tokens)
        self.assertTrue(torch.equal(labels_a, labels_b))
        self.assertEqual(labels_a[0].item(), labels_a[1].item())
        self.assertNotEqual(labels_a[0].item(), labels_a[2].item())

    def test_proposal_graph_dbscan_forward(self):
        module = AIRSModule(
            dim=32,
            graph_heads=4,
            memory_size=8,
            num_fpn_scales=1,
            graph_node_mode="proposal",
            use_dbscan=True,
            memory_mode="nonparametric_frozen",
            memory_reliability_mode="cosine",
        )
        fpn = [torch.randn(1, 32, 8, 8)]
        masks = torch.zeros(3, 16, 16, dtype=torch.bool)
        masks[0, 1:8, 1:8] = True
        masks[1, 2:9, 2:9] = True
        masks[2, 10:15, 10:15] = True
        scores = torch.tensor([0.9, 0.8, 0.7])
        enhanced_fpn, out = module(
            fpn,
            proposal_masks=[masks],
            proposal_scores=[scores],
            return_debug=True,
        )
        self.assertEqual(enhanced_fpn[0].shape, fpn[0].shape)
        self.assertEqual(len(out["prototype_indices"]), 1)
        for loss in out["losses"].values():
            self.assertTrue(torch.isfinite(loss).item())

        zero_masks = torch.zeros(1, 16, 16, dtype=torch.bool)
        zero_enhanced, zero_out = module(
            fpn,
            proposal_masks=[zero_masks],
            proposal_scores=[torch.tensor([0.5])],
            return_debug=True,
        )
        self.assertEqual(zero_enhanced[0].shape, fpn[0].shape)
        for loss in zero_out["losses"].values():
            self.assertTrue(torch.isfinite(loss).item())

    def test_candidate_gradients_reach_existing_core_modules(self):
        module = AIRSModule(
            dim=32,
            graph_heads=4,
            memory_size=8,
            num_fpn_scales=1,
            graph_node_mode="proposal",
            graph_edge_mode="iou_or_similarity",
            graph_residual_strength=0.25,
            use_dbscan=True,
            memory_mode="nonparametric_frozen",
            memory_reliability_mode="cosine",
        )
        fpn = [torch.randn(1, 32, 8, 8, requires_grad=True)]
        masks = torch.zeros(3, 16, 16, dtype=torch.bool)
        masks[0, 1:8, 1:8] = True
        masks[1, 2:9, 2:9] = True
        masks[2, 9:15, 9:15] = True
        enhanced, out = module(
            fpn,
            proposal_masks=[masks],
            proposal_scores=[torch.tensor([0.9, 0.8, 0.7])],
        )
        objective = enhanced[0].square().mean() + sum(out["losses"].values())
        objective.backward()
        gradients = (
            module.disentangler.instance_head.weight.grad,
            module.graph.layers[0].qkv.weight.grad,
            module.adapter.fuse[0].weight.grad,
            module.fusion_gate_parameters.grad,
        )
        for gradient in gradients:
            self.assertIsNotNone(gradient)
            self.assertTrue(torch.isfinite(gradient).all().item())
            self.assertGreater(gradient.abs().sum().item(), 0.0)

    def test_force_zero_gate_is_exact_fpn_identity(self):
        module = AIRSModule(
            dim=32,
            graph_heads=4,
            memory_size=8,
            num_fpn_scales=2,
        )
        module.set_force_zero_gate(True)
        fpn = [torch.randn(1, 32, 8, 8), torch.randn(1, 32, 4, 4)]
        enhanced, _ = module(fpn)
        for original, candidate in zip(fpn, enhanced):
            self.assertTrue(torch.equal(original, candidate))


if __name__ == "__main__":
    unittest.main()
