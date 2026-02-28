import numpy as np
import torch
import torch.nn as nn
from diff_models import diff_models
import random

# Partially based on https://github.com/ermongroup/CSDI
#  (MIT license)

class DiffRI_base(nn.Module):
    def __init__(self, target_dim, config, device, density):
        super().__init__()
        self.device = device
        self.target_dim = target_dim

        self.config = config
        self.emb_time_dim = config["model"]["timeemb"]
        self.emb_feature_dim = config["model"]["featureemb"]
        self.is_unconditional = config["model"]["is_unconditional"]
        self.target_strategy = config["model"]["target_strategy"]
        self.mode = config["model"]["mode"]

        self.density = density
        self.emb_total_dim = self.emb_time_dim + self.emb_feature_dim
        if self.is_unconditional == False:
            self.emb_total_dim += 1  # for conditional mask
        self.embed_layer = nn.Embedding(
            num_embeddings=self.target_dim, embedding_dim=self.emb_feature_dim
        )

        config_diff = config["diffusion"]
        config_diff["side_dim"] = self.emb_total_dim

        input_dim = 1 if self.is_unconditional == True else 2
        self.diffmodel = diff_models(config, input_dim)

        # parameters for diffusion models
        self.num_steps = config_diff["num_steps"]
        self.sampling_mode = str(self.config["model"].get("sampling", "DDPM")).upper()
        self.is_flow_mode = self.sampling_mode == "FLOW"
        self.flow_steps = int(self.config["model"].get("flow_steps", self.num_steps))
        self.flow_solver = str(self.config["model"].get("flow_solver", "euler")).lower()
        self.flow_edge_mode = str(self.config["model"].get("flow_edge_mode", "stochastic")).lower()
        self.flow_mean_mode = bool(self.config["model"].get("flow_mean_mode", False))
        self.flow_mean_fd_eps = float(self.config["model"].get("flow_mean_fd_eps", 0.05))
        self.flow_sampler = str(self.config["model"].get("flow_sampler", "iterative")).lower()
        if config_diff["schedule"] == "quad":
            self.beta = np.linspace(
                config_diff["beta_start"] ** 0.5, config_diff["beta_end"] ** 0.5, self.num_steps
            ) ** 2
        elif config_diff["schedule"] == "linear":
            self.beta = np.linspace(
                config_diff["beta_start"], config_diff["beta_end"], self.num_steps
            )

        self.alpha_hat = 1 - self.beta
        self.alpha = np.cumprod(self.alpha_hat)
        self.alpha_torch = torch.tensor(self.alpha).float().to(
            self.device).unsqueeze(1).unsqueeze(1)

    def time_embedding(self, pos, d_model=128):
        pe = torch.zeros(pos.shape[0], pos.shape[1], d_model).to(self.device)
        position = pos.unsqueeze(2)
        div_term = 1 / torch.pow(
            10000.0, torch.arange(0, d_model, 2).to(self.device) / d_model
        )
        pe[:, :, 0::2] = torch.sin(position * div_term)
        pe[:, :, 1::2] = torch.cos(position * div_term)
        return pe


    def get_inter_mask(self, observed_mask, mode="imputation"):
        B, K, L = observed_mask.shape

        cond_mask = torch.ones((B, K, L)).to(self.device)* observed_mask
        target_mask = torch.zeros((B, K, L)).to(self.device)
        # uncomment to test missing data
        rand_for_mask = torch.rand((B, K, L)).to(self.device) * observed_mask
        target_list = torch.zeros(B)
        for i in range(B):
            target = random.sample(range(K), 1)
            # print(masked_k)
            target_list[i] = target[0]

            sample_ratio = 0.5 
            num_observed = sum(observed_mask[i,target[0],:])
            num_masked = (num_observed * sample_ratio).round()
            rand_for_mask[i,target[0],:][rand_for_mask[i,target[0]].topk(int(num_masked)).indices] = -1
            
            if mode == "imputation":
                cond_mask[i,target[0],:][rand_for_mask[i,target[0]] <= 0] = 0
                target_mask[i,target[0],:][rand_for_mask[i,target[0],:]==-1] = 1
            else:
                raise NotImplementedError("Design your own way to train the model (e.g., train through prediction)")

        return cond_mask==1, target_mask==1, target_list

    def get_side_info(self, observed_tp, cond_mask):
        B, K, L = cond_mask.shape
        time_embed = self.time_embedding(
            observed_tp, self.emb_time_dim)  # (B,L,emb)
        time_embed = time_embed.unsqueeze(2).expand(-1, -1, K, -1)
        feature_embed = self.embed_layer(
            torch.arange(self.target_dim).to(self.device)
        )  # (K,emb)
        feature_embed = feature_embed.unsqueeze(
            0).unsqueeze(0).expand(B, L, -1, -1)
        side_info = torch.cat([time_embed, feature_embed], dim=-1)  # (B,L,K,*)
        side_info = side_info.permute(0, 3, 2, 1)  # (B,*,K,L)

        if self.is_unconditional == False:
            side_mask = cond_mask.unsqueeze(1)  # (B,1,K,L)
            side_info = torch.cat([side_info, side_mask], dim=1)

        return side_info

    def calc_loss_valid(
        self, observed_data, cond_mask, observed_mask, side_info, is_train, epoch_no, target_list, target_mask=None, set_t=-1
    ):
        loss_sum = 0
        for t in range(self.num_steps):  # calculate loss for all t
            loss = self.calc_loss(
                observed_data, cond_mask, observed_mask, side_info, is_train, set_t=t, target_mask=target_mask, target_list=target_list, epoch_no=epoch_no)
            loss_sum += loss.detach()
        return loss_sum / self.num_steps

    def calc_loss(
        self, observed_data, cond_mask, observed_mask, side_info, is_train, epoch_no, target_list, target_mask=None, set_t=-1
    ):
        B, K, L = observed_data.shape
        if is_train != 1:  # for validation
            t = (torch.ones(B) * set_t).long().to(self.device)
        else:
            t = torch.randint(0, self.num_steps, [B]).to(self.device)
        current_alpha = self.alpha_torch[t]  # (B,1,1)  np.cumprod(1-self.beta)
        noise = torch.randn_like(observed_data)
        noisy_data = (current_alpha ** 0.5) * observed_data + \
            (1.0 - current_alpha) ** 0.5 * noise
        if target_mask == None:
            target_mask = observed_mask - cond_mask
        total_input = self.set_input_to_diffmodel(
            noisy_data, observed_data, cond_mask, target_mask)
        predicted, l1_loss = self.diffmodel(
            total_input, side_info, t, target_list, epoch_no=epoch_no)  # (B,K,L)
        residual = (noise - predicted) * target_mask
        num_eval = target_mask.sum()
        l1_loss = torch.sum(l1_loss) / torch.numel(l1_loss)

        if self.config["exp_set"]["no-reg"]:
            # No regularization term in training
            loss = (residual ** 2).sum() / (num_eval if num_eval > 0 else 1)
        else:
            loss = (residual ** 2).sum() / (num_eval if num_eval >
                                            0 else 1) + 0.01 * torch.abs(l1_loss - self.density)
        return loss

    def calc_flow_loss_valid(
        self, observed_data, cond_mask, observed_mask, side_info, is_train, epoch_no, target_list, target_mask=None, set_t=-1
    ):
        loss_sum = 0
        for t in range(self.num_steps):
            loss = self.calc_flow_loss(
                observed_data,
                cond_mask,
                observed_mask,
                side_info,
                is_train,
                set_t=t,
                target_mask=target_mask,
                target_list=target_list,
                epoch_no=epoch_no,
            )
            loss_sum += loss.detach()
        return loss_sum / self.num_steps

    def calc_flow_loss(
        self, observed_data, cond_mask, observed_mask, side_info, is_train, epoch_no, target_list, target_mask=None, set_t=-1
    ):
        B, _, _ = observed_data.shape
        if target_mask is None:
            target_mask = observed_mask - cond_mask
        if is_train != 1:
            denom = max(self.num_steps - 1, 1)
            t_scalar = set_t / denom
            t = (torch.ones(B).to(self.device) * t_scalar).float()
        else:
            t = torch.rand(B).to(self.device)
        t = t.clamp(0.0, 1.0)
        t_reshape = t.unsqueeze(1).unsqueeze(2)

        noise = torch.randn_like(observed_data)
        flow_state = (1.0 - t_reshape) * observed_data + t_reshape * noise
        total_input = self.set_input_to_diffmodel(
            flow_state, observed_data, cond_mask, target_mask
        )

        step_index = torch.clamp(
            (t * (self.num_steps - 1)).long(), min=0, max=self.num_steps - 1
        )

        if self.flow_mean_mode:
            fixed_edges, _ = self.diffmodel.infer_edges(
                total_input.to(dtype=torch.float),
                target_list=target_list,
                epoch_no=epoch_no,
                record_edges=False,
                edge_mode=self.flow_edge_mode,
            )
            predicted, l1_loss = self.diffmodel(
                total_input,
                side_info,
                step_index,
                target_list,
                epoch_no=epoch_no,
                fixed_edges=fixed_edges,
                record_edges=False,
            )

            eps = min(max(self.flow_mean_fd_eps, 1e-4), 0.5)
            t_prev = (t - eps).clamp(min=0.0, max=1.0)
            t_prev_reshape = t_prev.unsqueeze(1).unsqueeze(2)
            delta_t = (t - t_prev).unsqueeze(1).unsqueeze(2).clamp(min=1e-4)

            flow_state_prev = (1.0 - t_prev_reshape) * observed_data + t_prev_reshape * noise
            total_input_prev = self.set_input_to_diffmodel(
                flow_state_prev, observed_data, cond_mask, target_mask
            )
            step_index_prev = torch.clamp(
                (t_prev * (self.num_steps - 1)).long(), min=0, max=self.num_steps - 1
            )
            with torch.no_grad():
                predicted_prev, _ = self.diffmodel(
                    total_input_prev,
                    side_info,
                    step_index_prev,
                    target_list,
                    epoch_no=None,
                    fixed_edges=fixed_edges,
                    record_edges=False,
                )

            target_velocity = noise - observed_data
            target_velocity_target = self.gather_target_prediction(target_velocity, target_list)
            target_mask_target = self.gather_target_prediction(target_mask, target_list)
            du_dt = (predicted.detach() - predicted_prev) / delta_t
            target_mean_velocity = target_velocity_target - t_reshape * du_dt
            residual = (target_mean_velocity.detach() - predicted) * target_mask_target
            num_eval = target_mask_target.sum()
        else:
            predicted, l1_loss = self.diffmodel(
                total_input, side_info, step_index, target_list, epoch_no=epoch_no
            )
            target_velocity = noise - observed_data
            residual = (target_velocity - predicted) * target_mask
            num_eval = target_mask.sum()

        l1_loss = torch.sum(l1_loss) / torch.numel(l1_loss)

        if self.config["exp_set"]["no-reg"]:
            loss = (residual ** 2).sum() / (num_eval if num_eval > 0 else 1)
        else:
            loss = (residual ** 2).sum() / (num_eval if num_eval > 0 else 1) + 0.01 * torch.abs(
                l1_loss - self.density
            )
        return loss

    def compute_alpha(self, beta, t):
        beta = torch.tensor(beta).to(self.device)
        beta = torch.cat([torch.zeros(1).to(self.device), beta], dim=0)

        a = (1 - beta).cumprod(dim=0).index_select(0, t + 1).view(-1, 1, 1, 1)
        return a

    # From https://github.com/ermongroup/ddim
    def generalized_steps(self, x, cond_mask, target_mask, side_info, seq, b, **kwargs):
        with torch.no_grad():
            n = x.size(0)
            seq_next = [-1] + list(seq[:-1])
            xt = torch.randn_like(x)
            xs = [xt.unsqueeze(1)]
            cond_data = (cond_mask * x).unsqueeze(1)
            for i, j in zip(reversed(seq), reversed(seq_next)):
                t = (torch.ones(n) * i).to(x.device)
                next_t = (torch.ones(n) * j).to(x.device)
                at = self.compute_alpha(b, t.long())
                at_next = self.compute_alpha(b, next_t.long())
                xt = xs[-1]  # .to('cuda')
                noisy_target = (target_mask.unsqueeze(1) * xt)
                diff_input = torch.cat([cond_data, noisy_target], dim=1)

                et, _ = self.diffmodel(diff_input.to(dtype=torch.float), side_info, torch.tensor(
                    [i]).to(self.device), target_list=kwargs['target_list'], epoch_no=None)
                x0_t = (xt - et.unsqueeze(1) * (1 - at).sqrt()) / at.sqrt()
                c1 = (
                    kwargs.get("eta", 0) * ((1 - at / at_next)
                                            * (1 - at_next) / (1 - at)).sqrt()
                )
                c2 = ((1 - at_next) - c1 ** 2).sqrt()

                xt_next = at_next.sqrt() * x0_t + c1 * torch.randn_like(x.unsqueeze(1)) + \
                    c2 * et.unsqueeze(1)
                xs.append(xt_next.to('cpu'))

        return xs[-1]

    def set_input_to_diffmodel(self, noisy_data, observed_data, cond_mask, target_mask):
        if self.is_unconditional == True:
            total_input = noisy_data.unsqueeze(1)  # (B,1,K,L)
        else:
            cond_obs = (cond_mask * observed_data).unsqueeze(1)
            noisy_target = (target_mask * noisy_data).unsqueeze(1)
            total_input = torch.cat(
                [cond_obs, noisy_target], dim=1)  # (B,2,K,L)
        return total_input

    def scatter_target_prediction(self, prediction, target_list, num_nodes):
        B, _, L = prediction.shape
        full_prediction = torch.zeros(B, num_nodes, L).to(prediction.device)
        indices = target_list.long()
        full_prediction[torch.arange(B), indices, :] = prediction.squeeze(1)
        return full_prediction

    def gather_target_prediction(self, values, target_list):
        B, _, L = values.shape
        index = target_list.long().view(B, 1, 1).expand(B, 1, L)
        return values.gather(1, index)

    def impute(self, observed_data, cond_mask, target_mask, side_info, n_samples, target_list):
        B, K, L = observed_data.shape

        imputed_samples = torch.zeros(B, n_samples, K, L).to(self.device)
        for i in range(n_samples):
            # generate noisy observation for unconditional model
            if self.is_unconditional == True:
                noisy_obs = observed_data
                noisy_cond_history = []
                for t in range(self.num_steps):
                    noise = torch.randn_like(noisy_obs)
                    noisy_obs = (self.alpha_hat[t] ** 0.5) * \
                        noisy_obs + self.beta[t] ** 0.5 * noise
                    noisy_cond_history.append(noisy_obs * cond_mask)

            current_sample = torch.randn_like(observed_data)

            if self.sampling_mode == 'DDPM':
                for t in range(self.num_steps - 1, -1, -1):
                    if self.is_unconditional == True:
                        diff_input = cond_mask * \
                            noisy_cond_history[t] + \
                            (1.0 - cond_mask) * current_sample
                        diff_input = diff_input.unsqueeze(1)  # (B,1,K,L)
                    else:
                        cond_obs = (cond_mask * observed_data).unsqueeze(1)
                        noisy_target = (
                            target_mask * current_sample).unsqueeze(1)
                        diff_input = torch.cat(
                            [cond_obs, noisy_target], dim=1)  # (B,2,K,L)
                    et, _ = self.diffmodel(diff_input.to(dtype=torch.float), side_info, torch.tensor(
                        [t]).to(self.device), target_list=target_list, epoch_no=None)

                    coeff1 = 1 / self.alpha_hat[t] ** 0.5
                    coeff2 = (1 - self.alpha_hat[t]) / \
                        (1 - self.alpha[t]) ** 0.5
                    current_sample = coeff1 * (current_sample - coeff2 * et)

                    if t > 0:
                        noise = torch.randn_like(current_sample)
                        sigma = (
                            (1.0 - self.alpha[t - 1]) /
                            (1.0 - self.alpha[t]) * self.beta[t]
                        ) ** 0.5
                        current_sample += sigma * noise

                imputed_samples[:, i] = current_sample.detach()

            elif self.sampling_mode == 'DDIM':

                if self.config['model']['schedule'] == "uniform":
                    skip = self.num_steps // self.config['model']['sample_step']
                    seq = range(0, self.num_steps, skip)
                elif self.config['model']['schedule'] == "quad":
                    seq = (
                        np.linspace(
                            0, np.sqrt(self.num_steps *
                                       0.8), self.config['model']['sample_step']
                        )
                        ** 2
                    )
                    seq = [int(s) for s in list(seq)]
                else:
                    raise NotImplementedError

                xs = self.generalized_steps(
                    observed_data, cond_mask, target_mask, side_info, seq, self.beta, eta=0.0, target_list=target_list)
                xs = xs.squeeze(1)
                imputed_samples[:, i] = xs.detach()
            elif self.sampling_mode == 'FLOW':
                flow_steps = max(1, self.flow_steps)
                dt = 1.0 / flow_steps
                cond_obs = (cond_mask * observed_data).unsqueeze(1)
                # Fixed graph is inferred once from conditioned observations.
                noisy_target = torch.zeros_like(cond_obs)
                graph_input = torch.cat([cond_obs, noisy_target], dim=1)
                fixed_edges, _ = self.diffmodel.infer_edges(
                    graph_input.to(dtype=torch.float),
                    target_list=target_list,
                    epoch_no=None,
                    record_edges=True,
                    edge_mode=self.flow_edge_mode,
                )

                def predict_velocity(sample_state, step_index_val):
                    step_index = torch.full(
                        (B,), step_index_val, dtype=torch.long
                    ).to(self.device)
                    cond_obs_local = (cond_mask * observed_data).unsqueeze(1)
                    noisy_target_local = (target_mask * sample_state).unsqueeze(1)
                    diff_input_local = torch.cat([cond_obs_local, noisy_target_local], dim=1)
                    velocity_local, _ = self.diffmodel(
                        diff_input_local.to(dtype=torch.float),
                        side_info,
                        step_index,
                        target_list=target_list,
                        epoch_no=None,
                        fixed_edges=fixed_edges,
                        record_edges=False,
                    )
                    return self.scatter_target_prediction(velocity_local, target_list, K)

                if self.flow_mean_mode and self.flow_sampler == "mean_one_step":
                    velocity_full = predict_velocity(current_sample, self.num_steps - 1)
                    current_sample = current_sample - velocity_full
                    current_sample = cond_mask * observed_data + target_mask * current_sample
                else:
                    for step in range(flow_steps, 0, -1):
                        normalized_t = step / flow_steps
                        step_index_val = min(
                            self.num_steps - 1,
                            int(round(normalized_t * (self.num_steps - 1))),
                        )

                        velocity_full = predict_velocity(current_sample, step_index_val)
                        if self.flow_solver == "heun" and step > 1:
                            euler_state = current_sample - dt * velocity_full
                            euler_state = cond_mask * observed_data + target_mask * euler_state

                            next_normalized_t = (step - 1) / flow_steps
                            next_step_index_val = min(
                                self.num_steps - 1,
                                int(round(next_normalized_t * (self.num_steps - 1))),
                            )
                            velocity_next = predict_velocity(euler_state, next_step_index_val)
                            current_sample = current_sample - 0.5 * dt * (velocity_full + velocity_next)
                        else:
                            current_sample = current_sample - dt * velocity_full
                        current_sample = cond_mask * observed_data + target_mask * current_sample
                imputed_samples[:, i] = current_sample.detach()
            else:
                raise NotImplementedError(f"Unsupported sampling mode: {self.sampling_mode}")

        return imputed_samples

    def forward(self, batch, epoch_no, is_train=1):
        (
            observed_data,
            observed_mask,
            observed_tp,
            _,
            _
        ) = self.process_data(batch)

        if self.target_strategy == "customed":
            cond_mask, target_mask, target_list = self.get_inter_mask(observed_mask, mode="imputation")
            # observed_data[(target_mask | cond_mask) == 0] = 0
        elif self.target_strategy == "random":
            cond_mask = self.get_randmask(observed_mask)
            target_mask = None
            target_list = None
        side_info = self.get_side_info(observed_tp, cond_mask)
        if self.is_flow_mode:
            loss_func = self.calc_flow_loss if is_train == 1 else self.calc_flow_loss_valid
        else:
            loss_func = self.calc_loss if is_train == 1 else self.calc_loss_valid
        return loss_func(observed_data, cond_mask, observed_mask, side_info, is_train, epoch_no=epoch_no, target_mask=target_mask, target_list=target_list)

    def evaluate(self, batch, s_list, n_samples):
        (
            observed_data,
            observed_mask,
            observed_tp,
            _,
            _,
        ) = self.process_data(batch)
        with torch.no_grad():
            # Here we evaulate model on imputing data.
            B, K, L = observed_mask.shape
            rand_for_mask = torch.rand((B, K, L)).to(self.device) * observed_mask
            cond_mask = observed_mask.clone()
            observed_data = observed_data * observed_mask
            # When evaluate the model, set 50% of the observed data to be conditional, remains to be target
            for i in range(B):
                sample_ratio = 0.5 
                num_observed = sum(observed_mask[i,s_list.item(),:])
                num_masked = (num_observed * sample_ratio).round()
                rand_for_mask[i,s_list.item(),:][rand_for_mask[i,s_list.item()].topk(int(num_masked)).indices] = -1
                cond_mask[i,s_list.item(),:][rand_for_mask[i,s_list.item()] <= 0] = 0
            target_mask = observed_mask - cond_mask
            side_info = self.get_side_info(observed_tp, cond_mask) 

            target_list = torch.ones(B) * s_list.item()
            samples = self.impute(observed_data, cond_mask=cond_mask, target_mask=target_mask, side_info=side_info, n_samples=n_samples, target_list=target_list)
         
        return samples, observed_data, target_mask, observed_mask, observed_tp

 
class DiffRI(DiffRI_base):
    def __init__(self, config, device, target_dim=10, density=0.5):
        super().__init__(target_dim=target_dim, config=config, device=device, density=density)
    def process_data(self, batch):
        observed_data = batch["observed_data"].to(self.device).float().clone()
        observed_mask = batch["observed_mask"].to(self.device).float().clone()
        observed_tp = batch["timepoints"].to(self.device).float().clone()
        cut_length = torch.zeros(len(observed_data)).long().to(self.device)
        for_pattern_mask = observed_mask
        
        return (
        observed_data,
        observed_mask,
        observed_tp,
        for_pattern_mask,
        cut_length,
        )       
