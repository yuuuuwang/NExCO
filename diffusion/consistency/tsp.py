import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from diffusion.consistency.meta import MetaConsistency
from diffusion.utils.tsp_utils import TSPEvaluator, batched_two_opt_torch, merge_sub_tours

import time


class TSPConsistency(MetaConsistency):
    def __init__(
        self,
        _args,
        sigma_max=1000,
        sigma_min=0,
        weight_schedule="uniform",
        boundary_func="truncate",
    ):
        super(TSPConsistency, self).__init__(
            sigma_max=sigma_max,
            sigma_min=sigma_min,
            weight_schedule=weight_schedule,
            boundary_func=boundary_func,
        )

    def consistency_losses(self, model, batch):
        edge_index = None
        if model.sparse:
            _, graph_data, point_indicator, _, _ = batch
            route_edge_flags = graph_data.edge_attr
            points = graph_data.x
            edge_index = graph_data.edge_index
            num_edges = edge_index.shape[1]
            batch_size = point_indicator.shape[0]
            adj_matrix = route_edge_flags.reshape((batch_size, num_edges // batch_size))
            t = torch.randint(1, model.diffusion.T + 1, [batch_size], device=points.device)
            t2 = (model.args.alpha * t).int()
        else:
            _, points, adj_matrix, _ = batch
            batch_size = points.shape[0]
            t = torch.randint(1, model.diffusion.T + 1, [batch_size], device=points.device)
            t2 = (model.args.alpha * t).int()

        x0 = F.one_hot(adj_matrix.long(), num_classes=2).float()
        if model.sparse:
            x0 = x0.unsqueeze(1)

        x_t, x_t2 = model.diffusion.consistency_sample(x0, t.cpu().numpy(), t2.cpu().numpy())

        if model.sparse:
            t = t.reshape(-1, 1).repeat(1, adj_matrix.shape[1]).reshape(-1)
            t2 = t2.reshape(-1, 1).repeat(1, adj_matrix.shape[1]).reshape(-1)
            x_t = x_t.reshape(-1)
            x_t2 = x_t2.reshape(-1)
            adj_matrix = adj_matrix.reshape(-1)
            points = points.reshape(-1, 2)
            edge_index = edge_index.float().to(adj_matrix.device).reshape(2, -1)

        model_output, denoise = self.denoise(model, points, x_t, t, edge_index, x0)
        model_output2, denoise2 = self.denoise(model, points, x_t2, t2, edge_index, x0)
        adj_matrix = adj_matrix.long()
        loss_func = nn.CrossEntropyLoss()
        loss = loss_func(denoise, adj_matrix) + loss_func(denoise2, adj_matrix)

        return loss

    def denoise(self, model, points, x_t, t, edge_index, x0):
        x_t = x_t * 2 - 1
        x_t = x_t * (1.0 + 0.05 * torch.rand_like(x_t))
        model_output = model(points, x_t, edge_index)

        c_skip, c_out = [
            self.append_dims(x, model_output.ndim)
            for x in self.get_scalings_for_boundary_condition(t)
        ]

        if not model.sparse:
            x0 = x0.permute(0, 3, 1, 2)
        else:
            x0 = x0.reshape((-1, 2))
        denoise = c_out * model_output + c_skip * x0

        return model_output, denoise

    def consistency_test_step(self, model, batch, batch_idx, split="test"):
        t_start = time.time()
        edge_index = None
        np_edge_index = None
        device = batch[-1].device
        original_edge_index = None

        if torch.cuda.is_available() and device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        if not model.sparse:
            _, points, adj_matrix, gt_tour = batch
            np_points = points.cpu().numpy()[0]
            np_gt_tour = gt_tour.cpu().numpy()[0]
        else:
            _, graph_data, point_indicator, _, gt_tour = batch
            route_edge_flags = graph_data.edge_attr
            points = graph_data.x
            edge_index = graph_data.edge_index
            original_edge_index = edge_index.clone()
            num_edges = edge_index.shape[1]
            batch_size = point_indicator.shape[0]
            adj_matrix = route_edge_flags.reshape((batch_size, num_edges // batch_size))
            points = points.reshape((-1, 2))
            edge_index = edge_index.reshape((2, -1))
            np_points = points.cpu().numpy()
            np_gt_tour = gt_tour.cpu().numpy().reshape(-1)
            np_edge_index = edge_index.cpu().numpy()

        if model.args.parallel_sampling > 1:
            if not model.sparse:
                points = points.repeat(model.args.parallel_sampling, 1, 1)
            else:
                points = points.repeat(model.args.parallel_sampling, 1)
                edge_index = model.duplicate_edge_index(
                    model.args.parallel_sampling, edge_index, np_points.shape[0], device
                )

        stacked_tours = []

        for _ in range(model.args.sequential_sampling):
            xt = torch.zeros_like(adj_matrix.float())
            if model.args.parallel_sampling > 1:
                if not model.sparse:
                    xt = xt.repeat(model.args.parallel_sampling, 1, 1)
                else:
                    xt = xt.repeat(model.args.parallel_sampling, 1)

            if model.sparse:
                xt = xt.reshape(-1)

            xt_scale = xt * 2 - 1
            xt_scale = xt_scale * (1.0 + 0.05 * torch.rand_like(xt.float(), device=device))

            x0_pred = model.forward(
                points.float().to(device),
                xt_scale,
                edge_index.long().to(device) if edge_index is not None else None
            )

            if not model.sparse:
                x0_pred = x0_pred.permute(0, 2, 3, 1).contiguous().softmax(-1)
            else:
                x0_pred = x0_pred.reshape((-1, 2)).softmax(dim=-1)

            alpha = model.args.m2

            adj_mat = x0_pred[..., 1].cpu().detach().numpy() + 1e-6
            tours, _ = merge_sub_tours(
                adj_mat, np_points, np_edge_index,
                sparse_graph=model.sparse,
                parallel_sampling=model.args.parallel_sampling,
                alpha=float(alpha),
                seed=getattr(model.args, "stitch_seed", None),
            )

            solved_tours, _ = batched_two_opt_torch(
                np_points.astype("float64"),
                np.array(tours).astype("int64"),
                max_iterations=model.args.two_opt_iterations,
                device=device,
            )

            stacked_tours.append(solved_tours)

        tsp_solver = TSPEvaluator(np_points)
        gt_cost = tsp_solver.evaluate(np_gt_tour)

        solved_tours = np.concatenate(stacked_tours, axis=0)

        solved_costs = [
            tsp_solver.evaluate(solved_tours[i]) for i in range(solved_tours.shape[0])
        ]
        best_solved_cost, best_id = np.min(solved_costs), np.argmin(solved_costs)
        gap = (best_solved_cost - gt_cost) / gt_cost * 100

        g_best_tour = solved_tours[best_id]

        mask = (x0_pred[..., 1] >= alpha).float()
        rewrite_solved_cost = best_solved_cost
        rewrite_gap = gap

        a, n = model.args.rewrite_ratio, model.args.rewrite_steps
        re_schedule = [a + i * (model.args.m1 - a) / n for i in range(n)]
        for re in range(model.args.rewrite_steps):
            g_x0 = model.tour2adj(
                g_best_tour,
                np_points,
                model.sparse,
                model.args.sparse_factor,
                original_edge_index,
            )

            g_x0 = g_x0.unsqueeze(0).to(device)
            if model.args.parallel_sampling > 1:
                if not model.sparse:
                    g_x0 = g_x0.repeat(model.args.parallel_sampling, 1, 1)
                else:
                    g_x0 = g_x0.repeat(model.args.parallel_sampling, 1)

            if model.sparse:
                g_x0 = g_x0.reshape(-1)

            g_xt = torch.bernoulli((g_x0 * mask * re_schedule[re]).clamp(0, 1))
            g_x0 = self.denoise_step(model, points, g_xt, device, edge_index)
            _mask = (g_x0 >= alpha).float()

            g_adj_mat = g_x0.float().cpu().detach().numpy() + 1e-6

            g_tours, _ = merge_sub_tours(
                g_adj_mat, np_points, np_edge_index,
                sparse_graph=model.sparse,
                parallel_sampling=model.args.parallel_sampling,
                alpha=float(alpha),
                seed=getattr(model.args, "stitch_seed", None),
            )

            g_solved_tours, _ = batched_two_opt_torch(
                np_points.astype("float64"),
                np.array(g_tours).astype("int64"),
                max_iterations=model.args.two_opt_iterations,
                device=device,
            )

            g_all_solved_costs = [
                tsp_solver.evaluate(g_solved_tours[i])
                for i in range(g_solved_tours.shape[0])
            ]
            rewrite_solved_cost_tmp, g_best_id = np.min(
                g_all_solved_costs
            ), np.argmin(g_all_solved_costs)

            if rewrite_solved_cost_tmp < rewrite_solved_cost:
                rewrite_solved_cost = rewrite_solved_cost_tmp
                g_best_tour = g_solved_tours[g_best_id]
                mask = _mask

            rewrite_gap = (rewrite_solved_cost - gt_cost) / gt_cost * 100

        if torch.cuda.is_available() and device.type == "cuda":
            gpu_mem = torch.cuda.memory_allocated(device) / 1024 ** 2
            gpu_max_mem = torch.cuda.max_memory_allocated(device) / 1024 ** 2
        else:
            gpu_mem = 0.0
            gpu_max_mem = 0.0

        metrics = {
            f"{split}/rewrite_ratio": float(model.args.rewrite_ratio),
            f"{split}/gap": gap,
            f"{split}/rewrite_gap": rewrite_gap,
            f"{split}/gt_cost": gt_cost,
            f"{split}/rewrite_solved_cost": rewrite_solved_cost,
            f"{split}/time": time.time() - t_start,
            f"{split}/gpu_memory_MB": gpu_mem,
            f"{split}/gpu_max_memory_MB": gpu_max_mem,
        }

        for k, v in metrics.items():
            model.log(k, v, on_epoch=True, sync_dist=True)
        model.log(
            f"{split}/solved_cost",
            best_solved_cost,
            prog_bar=True,
            on_epoch=True,
            sync_dist=True,
        )

        return metrics

    def denoise_step(self, model, points, xt, device, edge_index=None):
        with torch.no_grad():
            xt = xt.float()
            xt_scale = xt * 2 - 1
            xt_scale = xt_scale * (
                1.0 + 0.05 * torch.rand_like(xt.float(), device=device)
            )

            x0_pred = model.forward(
                points.float().to(device),
                xt_scale.to(device),
                edge_index.long().to(device) if edge_index is not None else None,
            )

            if not model.sparse:
                x0_pred_prob = (
                    x0_pred.permute((0, 2, 3, 1)).contiguous().softmax(dim=-1)
                )
            else:
                x0_pred_prob = x0_pred.reshape((-1, 2)).softmax(dim=-1)

            return x0_pred_prob[..., 1]
