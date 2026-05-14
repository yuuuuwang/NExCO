import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from diffusion.consistency.meta import MetaConsistency
from diffusion.utils.diffusion_schedulers import InferenceSchedule
from diffusion.utils.cvrp_utils import TSPEvaluator, merge_tours

import time


class CVRPConsistency(MetaConsistency):
    def __init__(
        self,
        args,
        sigma_max=1000,
        sigma_min=0,
        weight_schedule="uniform",
        boundary_func="truncate",
    ):
        super(CVRPConsistency, self).__init__(
            sigma_max=sigma_max,
            sigma_min=sigma_min,
            weight_schedule=weight_schedule,
            boundary_func=boundary_func,
        )
        self.args = args

    def consistency_losses(self, model, batch):
        edge_index = None
        if model.sparse:
            idx, points, dis_matrix, adj_matrix, tourdata = batch
        else:
            idx, points, dis_matrix, adj_matrix, tourdata = batch

        t = torch.randint(
                1, model.diffusion.T + 1, [idx.shape[0]], device=points.device
            )
        t2 = (model.args.alpha * t).int()

        x0 = F.one_hot(
            adj_matrix.long(), num_classes=2
        ).float()  # B, N, N, 2 if not sparse else B, N*N, 2
        if model.sparse:
            x0 = x0.unsqueeze(1)  # B, 1, N*K, 2

        x_t, x_t2 = model.diffusion.consistency_sample(x0, t.cpu().numpy(), t2.cpu().numpy())

        if model.sparse:
            t = t.reshape(-1, 1).repeat(1, adj_matrix.shape[1]).reshape(-1)
            t2 = t2.reshape(-1, 1).repeat(1, adj_matrix.shape[1]).reshape(-1)
            x_t = x_t.reshape(-1)
            x_t2 = x_t2.reshape(-1)
            adj_matrix = adj_matrix.reshape(-1)
            points = points.reshape(-1, 2)
            edge_index = edge_index.float().to(adj_matrix.device).reshape(2, -1)

        model_output, denoise = self.denoise(model, points, x_t, t, dis_matrix, edge_index, x0)
        model_output2, denoise2 = self.denoise(model, points, x_t2, t2, dis_matrix, edge_index, x0)
        adj_matrix = adj_matrix.long()
        loss_func = nn.CrossEntropyLoss()
        loss = loss_func(denoise, adj_matrix) + loss_func(denoise2, adj_matrix)

        return loss

    def denoise(self, model, points, x_t, t, dis_matrix, edge_index, x0):
        x_t = x_t * 2 - 1
        x_t = x_t * (1.0 + 0.05 * torch.rand_like(x_t))
        model_output = model(
            points, x_t, dis_matrix, edge_index
        )  # B, 2, N, N if not sparse else B*N*K, 2; k is the sparse factor

        c_skip, c_out = [
            self.append_dims(x, model_output.ndim)
            for x in self.get_scalings_for_boundary_condition(t)
        ]  # B, 1, 1, 1 or B*N*K, 1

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
        device = batch[0].device
        original_edge_index = None

        if not model.sparse:
            idx, points, dis_matrix, adj_matrix, tourdata = batch
            tour_lens = tourdata.tour_len.view(-1).tolist()  # [B]
            gt_tour = torch.split(tourdata.tour, tour_lens)
            np_points = points.cpu().numpy()
            np_gt_tour = gt_tour[0].cpu().numpy()
            np_dis_matrix = dis_matrix.cpu()[0]
        else:
            idx, graph_data, demands, adj_matrix, capacity, point_indicator, edge_indicator, gt_tour = batch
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
        # t_read = time.time()
        # Initialize with original diffusion
        stacked_tours = []

        for _ in range(model.args.sequential_sampling):

            # if self.args.diffusion_schedule != 'abs':
            #     xt = torch.randn_like(adj_matrix.float())
            # else:
            xt = torch.zeros_like(adj_matrix.float())
            if model.args.parallel_sampling > 1:
                if not model.sparse:
                    xt = xt.repeat(model.args.parallel_sampling, 1, 1)
                else:
                    xt = xt.repeat(model.args.parallel_sampling, 1)  # [B, E]

            if model.sparse:
                xt = xt.reshape(-1)  # [E]
            # t_xt = time.time()
            # Diffusion iterations
            steps = model.args.inference_diffusion_steps
            time_schedule = InferenceSchedule(
                inference_schedule=model.args.inference_schedule,
                T=model.diffusion.T,
                inference_T=steps,
            )
            # t_schedule = time.time()
            counts = torch.tensor(np.zeros(20))

            for i in range(steps):
                # t_for = time.time()
                t1, t2 = time_schedule(i)
                t1 = torch.tensor([t1], device=device).float()

                # [B, N, N], heatmap score
                xt_scale = xt * 2 - 1
                xt_scale = xt_scale * (1.0 + 0.05 * torch.rand_like(xt.float(), device=device))
                # t_init = time.time()
                x0_pred = model.forward(
                    points.float().to(device),      # b*s*n, 2 (4000, 2)
                    xt_scale,   # b*s*n*n (200000)
                    dis_matrix,   # Edge distance matrix for cvrp
                    edge_index.long().to(device) if edge_index is not None else None,   # 2, 200000
                )  # b, 2, n, n
                # t_model = time.time()
                if not model.sparse:
                    x0_pred = x0_pred.permute(0, 2, 3, 1).contiguous().softmax(-1)
                else:
                    x0_pred = x0_pred.reshape((-1, 2)).softmax(
                        dim=-1
                    )  # n*k, 2; k is te sparse factor

                alpha = model.args.m2
                mask = (x0_pred[..., 1] >= alpha).float()
                xt = mask
            adj_mat = x0_pred[..., 1].cpu().detach().numpy() + 1e-6  # [B, N, N]

            t_adj = time.time()
            t3 = t_adj-t_start
            solved_tours = merge_tours(  # [B, N+1], list
                adj_mat,
                np_points,
                np_edge_index,
                sparse_graph=model.sparse,
                parallel_sampling=model.args.parallel_sampling,
                use_ls = model.args.two_opt_iterations
            )
            t4 = time.time() - t_adj
            # Refine using 2-opt
            # solver_tours,  [B, N+1] ndarray, the visiting sequence of each city
            # t_opt = time.time()
            stacked_tours.append(solved_tours)

        tsp_solver = TSPEvaluator(np_dis_matrix)  # np_points: [N, 2] ndarray
        gt_cost = tsp_solver.evaluate(np_gt_tour)  # np_gt_tour: [N+1] ndarray
        # t_eval = time.time()
        solved_tours = np.concatenate(stacked_tours, axis=0)  # [B, N+1] ndarray
        # solved_tours = np.array(stacked_tours)  # [B, N+1] ndarray

        all_solved_costs = [
            tsp_solver.evaluate(solved_tours[i]) for i in range(solved_tours.shape[0])
        ]
        best_solved_cost, best_id = np.min(all_solved_costs), np.argmin(
            all_solved_costs
        )
        gap = (best_solved_cost - gt_cost) / gt_cost * 100

        g_best_tour = solved_tours[best_id]  # [N+1] ndarray

        guided_gap, g_best_solved_cost = -1.0, -1.0

        # Local Rewrite
        if model.args.rewrite:
            alpha = model.args.m2
            mask = (x0_pred[..., 1] >= alpha).float()
            g_best_solved_cost = best_solved_cost

            a, n = model.args.rewrite_ratio, model.args.rewrite_steps
            re_schedule = [a + i * (model.args.m1 - a) / n for i in range(n)]

            for re in range(model.args.rewrite_steps):
                g_stacked_tours = []
                # optimal adjacent matrix
                g_x0 = model.tour2adj(
                    g_best_tour,
                    np_points.shape[1],
                    model.sparse,
                    model.args.sparse_factor,
                    original_edge_index,
                )

                g_x0 = g_x0.unsqueeze(0).to(device)  # [1, N, N] or [1, N]
                if model.args.parallel_sampling > 1:
                    if not model.sparse:
                        g_x0 = g_x0.repeat(
                            model.args.parallel_sampling, 1, 1
                        )  # [1, N ,N] -> [B, N, N]
                    else:
                        g_x0 = g_x0.repeat(model.args.parallel_sampling, 1)

                if model.sparse:
                    g_x0 = g_x0.reshape(-1)

                # add noise for the steps_T samples, namely rewrite
                g_xt = torch.bernoulli(mask * re_schedule[re] * g_x0.clamp(0, 1))  # [B, N, N]
                g_x0 = self.denoise_step(model, points, g_xt, dis_matrix,device, edge_index)
                mask = (g_x0 >= alpha).float()
                # g_x0 = self.denoise_step(model, points, mask * g_xt_prob[..., 1], t, device, edge_index)

                g_adj_mat = g_x0.float().cpu().detach().numpy() + 1e-6

                g_solved_tours = merge_tours(  # [B, N+1], list
                    g_adj_mat,
                    np_points,
                    np_edge_index,
                    sparse_graph=model.sparse,
                    parallel_sampling=model.args.parallel_sampling,
                    use_ls=model.args.two_opt_iterations
                )

                for g_tour in g_solved_tours:
                    g_stacked_tours.append(g_tour)

                g_solved_tours = np.array(g_stacked_tours)

                g_all_solved_costs = [
                    tsp_solver.evaluate(g_solved_tours[i])
                    for i in range(g_solved_tours.shape[0])
                ]
                g_best_solved_cost_tmp, g_best_id = np.min(
                    g_all_solved_costs
                ), np.argmin(g_all_solved_costs)

                if g_best_solved_cost_tmp < g_best_solved_cost:
                    g_best_solved_cost = g_best_solved_cost_tmp
                    g_best_tour = g_solved_tours[g_best_id]

                guided_gap = (g_best_solved_cost - gt_cost) / gt_cost * 100

            # print("gap: {}% -> {}%".format(gap, guided_gap))

            # gap = guided_gap
            # best_solved_cost = g_best_solved_cost

        #     gap = guided_gap
        #     best_solved_cost = g_best_solved_cost
        better = 0.0
        match = 0.0
        worse = 0.0
        if gap < -1e-12:
            better = 1.0
        elif gap < 1e-12:
            match = 1.0
        else:
            worse = 1.0
            # self.gap_list.append(gap)
        if model.args.rewrite:
            metrics = {
                f"{split}/rewrite_ratio": float(model.args.rewrite_ratio),
                f"{split}/gap": gap,
                f"{split}/guided_gap": guided_gap,
                f"{split}/gt_cost": gt_cost,
                f"{split}/guided_solved_cost": g_best_solved_cost,
                f"{split}/time": time.time() - t_start,
                # f"{split}/better": better,
                # f"{split}/match": match,
                # f"{split}/worse": worse,
                f"{split}/Count0": counts[0].cpu(),
                f"{split}/Count1": counts[1].cpu(),
                f"{split}/Count2": counts[2].cpu(),
                f"{split}/Count3": counts[3].cpu(),
                f"{split}/Count4": counts[4].cpu(),
            }
        else:
            metrics = {
                f"{split}/gap": gap,
                f"{split}/gt_cost": gt_cost,
                f"{split}/time": time.time() - t_start,
                # f"{split}/better": better,
                # f"{split}/match": match,
                # f"{split}/worse": worse,
                # f"time 0 read": t_read-t_start,
                # f"time 1 xt": t_xt-t_read,
                # f"time 2 schedule": t_schedule-t_xt,
                # f"time 3 init": t_init-t_for,
                # f"time 4 model0": t_model-t_init,
                # f"time 4_1  ":t_back,
                # f"time 5 adj": t_adj-t_schedule,
                # f"time 6 merge": t_merge-t_adj,
                # f"time 7 opt": t_opt-t_merge,
                # f"time 8 complete": time.time() - t_start,
                f"{split}/Count0": counts[0].cpu(),
                f"{split}/Count1": counts[1].cpu(),
                f"{split}/Count2": counts[2].cpu(),
                f"{split}/Count3": counts[3].cpu(),
                f"{split}/Count4": counts[4].cpu(),
                f"{split}/Count5": counts[5].cpu(),
                f"{split}/Count6": counts[6].cpu(),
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

    def denoise_step(self, model, points, xt, dis_matrix, device, edge_index=None):
        with torch.no_grad():
            xt = xt.float()  # b, n, n
            xt_scale = xt * 2 - 1
            xt_scale = xt_scale * (
                1.0 + 0.05 * torch.rand_like(xt.float(), device=device)
            )

            # [b, 2, n, n]
            x0_pred = model.forward(
                points.float().to(device),
                xt_scale.to(device),
                dis_matrix,
                edge_index.long().to(device) if edge_index is not None else None,
            )

            if not model.sparse:
                x0_pred_prob = (
                    x0_pred.permute((0, 2, 3, 1)).contiguous().softmax(dim=-1)
                )
            else:
                x0_pred_prob = x0_pred.reshape((-1, 2)).softmax(dim=-1)

            return x0_pred_prob[..., 1]

    def guided_denoise_step(
        self, model, points, xt_prob, x0, t, device, edge_index=None
    ):
        # xt_prob [B, N, N, 2]
        torch.set_grad_enabled(True)

        # straight-through gumbel-Softmax
        xt_prob.requires_grad = True
        xt = xt_prob[..., 1].float()
        # xt = F.gumbel_softmax(xt_prob, tau=1, hard=True, dim=-1)[...,1]
        xt = xt.float()

        # b, n, n
        # xt.requires_grad = True

        with torch.inference_mode(False):
            xt_scale = xt * 2 - 1
            xt_scale = xt_scale * (
                1.0 + 0.05 * torch.rand_like(xt.float(), device=device)
            )
            # [b, 2, n, n]
            x0_pred = model.forward(
                points.float().to(device),
                xt_scale.to(device),
                t.float().to(device),
                edge_index.long().to(device) if edge_index is not None else None,
            )

            # Compute loss
            loss_func = nn.CrossEntropyLoss()
            bce_loss = loss_func(x0_pred, x0.long())

            if not model.sparse:
                p_theta = x0_pred.permute((0, 2, 3, 1)).contiguous().softmax(dim=-1)
            else:
                p_theta = x0_pred.reshape((-1, 2)).softmax(dim=-1)

            if not model.sparse:
                dis_matrix = model.points2adj(points)
                cost_est = (dis_matrix * p_theta[..., 1]).sum()
                # cost_est.requires_grad_(True)
                # cost_est.backward()
            else:
                dis_matrix = torch.sqrt(
                    torch.sum(
                        (points[edge_index.T[:, 0]] - points[edge_index.T[:, 1]]) ** 2,
                        dim=1,
                    )
                )

                cost_est = (dis_matrix * p_theta[..., 1]).sum()
                # cost_est.requires_grad_(True)
                # cost_est.backward()

            loss = self.args.c1 * bce_loss + self.args.c2 * cost_est
            loss.backward()
            # if model.args.norm is True:
            #     xt.grad = torch.nn.functional.normalize(xt.grad, p=2, dim=-1)
        torch.set_grad_enabled(False)
        assert xt_prob.grad is not None

        # compute p_phi
        with torch.no_grad():
            # scale = 50
            p_phi = torch.exp(-xt_prob.grad)
            if model.sparse:
                p_phi = p_phi.reshape(p_theta.shape)
            xt_prob_u = (xt_prob * p_phi) / torch.sum(
                (xt_prob * p_phi), dim=-1, keepdim=True
            )

            xt_u = torch.bernoulli(xt_prob_u[..., 1].clamp(0, 1))
            xt_u = xt_u.float()  # b, n, n
            xt_scale_u = xt_u * 2 - 1
            xt_scale_u = xt_scale_u * (
                1.0 + 0.05 * torch.rand_like(xt_u.float(), device=device)
            )       # b*n

            # [b, 2, n, n]
            x0_pred_u = model.forward(
                points.float().to(device),
                xt_scale_u.to(device),
                t.float().to(device),
                edge_index.long().to(device) if edge_index is not None else None,
            )

            if not model.sparse:
                x0_pred_prob_u = (
                    x0_pred_u.permute((0, 2, 3, 1)).contiguous().softmax(dim=-1)
                )
            else:
                x0_pred_prob_u = x0_pred_u.reshape((-1, 2)).softmax(dim=-1)
            output = torch.concat((p_theta[..., 1], x0_pred_prob_u[..., 1]), dim=0)
            # output = torch.concat((x0_pred_prob_u[..., 1], x0_pred_prob_u[..., 1]), dim=0)
            # output = torch.concat((p_theta[..., 1], p_theta[..., 1]), dim=0)
            return output
