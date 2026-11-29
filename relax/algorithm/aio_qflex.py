"""AIO-QFlex particle targets and off-policy update."""

from time import perf_counter
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from relax.algorithm.flow_exp import FlowExp, FlowExpOptStates
from relax.network.flow import FlowParams


class AIOTrainState(NamedTuple):
    params: FlowParams
    opt_state: FlowExpOptStates
    tau_ess: jax.Array


def construct_aio_flow(
    key,
    obs,                 # shape: (B, obs_dim)
    z_init,              # shape: (B, K, act_dim)  从源高斯采样的 K 个隐空间粒子
    q_apply,
    q1_params, q1_state,
    q2_params, q2_state,
    grad_step_num: int,
    grad_step_size: float,
    beta_opt: float,
    lambda_precond: float,
    tau_lang: float,
    use_latent_mirror: bool,
    use_affine_precond: bool,
    use_optimistic_ucb: bool,
):
    B, K, D = z_init.shape
    max_step_norm = 2.0 * jnp.sqrt(D)

    particle_obs = jnp.repeat(obs, K, axis=0)

    if not use_latent_mirror:
        z_init = jnp.clip(z_init, -1.0, 1.0)

    def val_fn(z):
        action = jnp.tanh(z) if use_latent_mirror else z
        action = action.reshape(B * K, D)
        q1, _ = q_apply(q1_params, q1_state, particle_obs, action, is_training=False)
        q2, _ = q_apply(q2_params, q2_state, particle_obs, action, is_training=False)
        if use_optimistic_ucb:
            return (0.5 * (q1 + q2) + 0.5 * beta_opt * jnp.abs(q1 - q2)).reshape(B, K)
        return jnp.minimum(q1, q2).reshape(B, K)

    grad_fn = jax.grad(lambda z: val_fn(z).sum())

    step_keys = jax.random.split(key, grad_step_num)

    def scan_step(z_curr, step_key):
        # z_curr: (B, K, D)
        g = grad_fn(z_curr)  # (B, K, D)

        if use_affine_precond:
            # 1. 中心化粒子矩阵 dZ: (B, K, D)
            z_mean = jnp.mean(z_curr, axis=1, keepdims=True)
            dz = z_curr - z_mean
            mean_var = jnp.mean(dz ** 2, axis=(1, 2), keepdims=True)
            scale = mean_var + lambda_precond + 1e-6

            # Normalize the regularized covariance by its average diagonal.
            coeff = jnp.einsum("bkd,bjd->bkj", g, dz) / K
            precond_g = (jnp.einsum("bkj,bjd->bkd", coeff, dz) + lambda_precond * g) / scale
        else:
            precond_g = g

        # 稳定步长截断（防止单步爆炸）
        g_norm = jnp.linalg.norm(precond_g, axis=-1, keepdims=True)
        eta_eff = jnp.minimum(grad_step_size, max_step_norm / (g_norm + 1e-6))
        z_next = z_curr + eta_eff * precond_g

        # 3. 各向异性协方差对齐 Langevin 探索噪声 (唤醒原仓库闲置的 noises 机制)
        if tau_lang > 0.0:
            k1, k2 = jax.random.split(step_key)
            if use_affine_precond:
                zeta = jax.random.normal(k1, shape=(B, K, K))
                xi = jax.random.normal(k2, shape=(B, K, D))
                noise = (
                    jnp.einsum("bkj,bjd->bkd", zeta, dz) / jnp.sqrt(K)
                    + jnp.sqrt(lambda_precond) * xi
                ) / jnp.sqrt(scale)
            else:
                noise = jax.random.normal(k1, shape=(B, K, D))
            z_next = z_next + jnp.sqrt(2.0 * eta_eff * tau_lang) * noise

        # 隐空间软边界防止 tanh 彻底梯度消失 (|z| <= 5 => |tanh(z)| <= 0.9999)
        if use_latent_mirror:
            z_next = jnp.clip(z_next, -5.0, 5.0)
        else:
            z_next = jnp.clip(z_next, -1.0, 1.0)
        return z_next, None

    z_final, _ = jax.lax.scan(scan_step, z_init, step_keys)
    z_final = jax.lax.stop_gradient(z_final)

    # 计算初始与末端乐观价值，供正改进过滤与监控使用
    q_init = jax.lax.stop_gradient(val_fn(z_init))    # (B, K)
    q_final = jax.lax.stop_gradient(val_fn(z_final))  # (B, K)
    return z_final, q_init, q_final


def particle_targets(z_init, z_final, q_init, q_final, tau_ess, use_pos_filter):
    B, K = q_init.shape
    delta_q = q_final - q_init  # (B, K)

    if use_pos_filter:
        pos_mask = delta_q > 0.0                                  # (B, K)
        has_pos = jnp.any(pos_mask, axis=-1, keepdims=True)       # (B, 1)

        # 仅在正改进粒子上做 softmax 归一化；全非正时退化为 stay target (z_final = z_init)
        pos_delta = jnp.where(pos_mask, delta_q, 0.0)
        pos_scale = jnp.sum(pos_delta, axis=-1, keepdims=True) / (
            jnp.sum(pos_mask, axis=-1, keepdims=True) + 1e-6
        )
        norm_delta = pos_delta / (pos_scale + 1e-6)
        masked_logits = jnp.where(pos_mask, norm_delta / (tau_ess + 1e-6), -1e9)
        w_pos = jax.nn.softmax(masked_logits, axis=-1)
        w_uniform = jnp.ones((B, K)) / K
        weights = jnp.where(has_pos, w_pos, w_uniform)            # (B, K)
        z_target = jnp.where(has_pos[..., None], z_final, z_init) # (B, K, D)
    else:
        weights = jnp.ones((B, K)) / K
        z_target = z_final
        pos_mask = delta_q > 0.0

    # 计算有效样本量 ESS（用于自适应更新 tau_ess）
    ess = jnp.mean(1.0 / (jnp.sum(weights ** 2, axis=-1) + 1e-8))

    return weights, z_target, {
        "ess": ess,
        "pos_improve_ratio": jnp.mean(pos_mask),
        "mean_delta_q": jnp.mean(delta_q),
        "flow_superiority_ratio": jnp.mean(jnp.max(q_final, axis=-1) > jnp.mean(q_init, axis=-1)),
    }


def weighted_cfm(key, obs, z_init, z_target, weights, vf_apply, vf_params, vf_state):
    batch, particles, dim = z_init.shape
    t = jax.random.uniform(key, (batch, particles, 1))
    target_velocity = z_target - z_init
    z_t = z_init + t * target_velocity
    flat_inputs = (jnp.repeat(obs, particles, axis=0), z_t.reshape(-1, dim), t.reshape(-1, 1))
    prediction, vf_state = vf_apply(vf_params, vf_state, *flat_inputs, is_training=True)
    mse = jnp.mean((prediction.reshape(z_init.shape) - target_velocity) ** 2, axis=-1)
    return jnp.mean(jnp.sum(weights * mse, axis=-1)), vf_state, flat_inputs


def compute_tanh_flow_entropy_loss(
    key,
    obs_flat,      # (B*K, obs_dim) —— 为提速可只取前 B 个样本计算
    z_t_flat,      # (B*K, D)
    t_flat,        # (B*K, 1)
    velocity_field_apply,
    vf_params,
    vf_state,
    use_latent_mirror,
):
    # 取子批 (前 B 条) 即可大幅降低额外开销
    B_sub = obs_flat.shape[0] // 4 if obs_flat.shape[0] >= 512 else obs_flat.shape[0]
    o_sub, z_sub, t_sub = obs_flat[:B_sub], jax.lax.stop_gradient(z_t_flat[:B_sub]), t_flat[:B_sub]

    # Rademacher 随机向量 eps in {-1, +1}^D
    eps = jax.random.rademacher(key, shape=z_sub.shape, dtype=z_sub.dtype)

    def vf_of_z(z_in):
        v, _ = velocity_field_apply(vf_params, vf_state, o_sub, z_in, t_sub, is_training=False)
        return v

    # 单次 JVP 同时得到 v_pred 和 J_v @ eps
    v_pred, jvp_out = jax.jvp(vf_of_z, (z_sub,), (eps,))
    div_z = jnp.sum(eps * jvp_out, axis=-1)                            # Hutchinson trace
    tanh_corr = 2.0 * jnp.sum(jnp.tanh(z_sub) * v_pred, axis=-1)       # tanh Jacobian 修正
    div_a = div_z - tanh_corr if use_latent_mirror else div_z                                          # 动作空间瞬时熵增

    # 最大化动作空间熵 => 最小化 -div_a
    ent_loss = -jnp.mean(div_a)
    return ent_loss, jnp.mean(div_a)


class AIOQFlex(FlowExp):
    """Qflex with multi-particle optimistic flow targets."""

    def __init__(
        self, agent, params, *, num_particles=8, beta_opt=0.5,
        lambda_precond=1e-2, tau_lang=1e-4, target_ess_ratio=0.5,
        init_tau_ess=1.0, alpha_ent_init=1e-3, target_entropy_scale=-0.5,
        src_align_weight=0.05, use_affine_precond=True, use_optimistic_ucb=True,
        use_pos_filter=True, use_flow_entropy=False, use_flow_td_target=False,
        td_flow_steps=5, **kwargs,
    ):
        super().__init__(agent, params, **kwargs)
        log_alpha = jnp.log(jnp.asarray(alpha_ent_init, dtype=jnp.float32))
        self.state = AIOTrainState(
            self.state.params._replace(log_alpha=log_alpha),
            self.state.opt_state._replace(log_alpha=self.log_alpha_optim.init(log_alpha)),
            jnp.asarray(init_tau_ess, dtype=jnp.float32),
        )
        vf_apply = agent.velocity_field.apply

        def stateless_update(key, state, data):
            p, opt, tau_ess = state
            td_key, ref_key, particles_key, ascent_key, cfm_key, entropy_key, action_key = jax.random.split(key, 7)
            obs, next_obs, action, reward = (
                jnp.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
                for x in (data.obs, data.next_obs, data.action, data.reward)
            )

            if use_flow_td_target:
                next_action = agent.sample_latent_flow(
                    td_key, (p.velocity_field, p.reference_gn, p.exp_prob),
                    (p.velocity_field_state, p.reference_gn_state), next_obs, td_flow_steps,
                )[0]
            else:
                next_action = agent.evaluate_reference_latent(
                    td_key, p.reference_gn, p.reference_gn_state, next_obs,
                )[1]
            paired_obs = jnp.concatenate([obs, next_obs])
            paired_action = jnp.concatenate([action, jax.lax.stop_gradient(next_action)])

            def paired_q(params, bn_state):
                values, bn_state = agent.q(params, bn_state, paired_obs, paired_action, is_training=True)
                current, target = jnp.split(values, 2)
                return current, target, bn_state

            target1 = paired_q(p.q1, p.q1_state)[1]
            target2 = paired_q(p.q2, p.q2_state)[1]
            backup = jax.lax.stop_gradient(
                reward * self.reward_scale + (1 - data.done) * self.gamma * jnp.minimum(target1, target2)
            )

            def critic_loss(params, bn_state):
                current, _, bn_state = paired_q(params, bn_state)
                return jnp.mean((current - backup) ** 2), bn_state

            def train_critic(params, bn_state, opt_state):
                (loss, bn_state), grads = jax.value_and_grad(critic_loss, has_aux=True)(params, bn_state)
                updates, opt_state = self.q_optim.update(grads, opt_state)
                return optax.apply_updates(params, updates), bn_state, opt_state, loss

            q1, q1_state, q1_opt, q1_loss = train_critic(p.q1, p.q1_state, opt.q1)
            q2, q2_state, q2_opt, q2_loss = train_critic(p.q2, p.q2_state, opt.q2)

            (mean, std), _ = agent.reference_gn.apply(p.reference_gn, p.reference_gn_state, obs, is_training=False)
            noise = jax.random.normal(particles_key, (obs.shape[0], num_particles, agent.act_dim))
            source = jnp.clip(mean[:, None, :] + std[:, None, :] * noise, -5.0, 5.0)
            if not agent.use_latent_mirror:
                source = jnp.tanh(source)
            endpoint, q_init, q_final = construct_aio_flow(
                ascent_key, obs, source, agent.q, p.target_q1, q1_state, p.target_q2, q2_state,
                self.grad_step_num, self.grad_step_size, beta_opt, lambda_precond, tau_lang,
                agent.use_latent_mirror, use_affine_precond, use_optimistic_ucb,
            )
            weights, endpoint, metrics = particle_targets(source, endpoint, q_init, q_final, tau_ess, use_pos_filter)
            alignment_target = jax.lax.stop_gradient(jnp.sum(weights[..., None] * endpoint, axis=1))

            def reference_loss(params):
                _, action, logp, mean, _, ref_state = agent.evaluate_reference_latent(
                    ref_key, params, p.reference_gn_state, obs, is_training=True,
                )
                value1, _ = agent.q(p.target_q1, q1_state, obs, action, is_training=False)
                value2, _ = agent.q(p.target_q2, q2_state, obs, action, is_training=False)
                loss = -jnp.mean(jnp.minimum(value1, value2))
                if use_flow_entropy or use_flow_td_target:
                    coords = mean if agent.use_latent_mirror else jnp.tanh(mean)
                    loss += src_align_weight * jnp.mean(jnp.sum((coords - alignment_target) ** 2, axis=-1))
                ref_entropy = -jnp.mean(jax.lax.stop_gradient(logp))
                return loss, (ref_state, ref_entropy)

            (ref_loss, (ref_state, ref_entropy)), ref_grad = jax.value_and_grad(reference_loss, has_aux=True)(p.reference_gn)
            ref_updates, ref_opt = self.reference_gn_optim.update(ref_grad, opt.reference_gn)
            ref_params = optax.apply_updates(p.reference_gn, ref_updates)

            def velocity_loss(params):
                cfm, vf_state, inputs = weighted_cfm(
                    cfm_key, obs, source, endpoint, weights, vf_apply, params, p.velocity_field_state,
                )
                divergence = jnp.zeros_like(cfm)
                if use_flow_entropy:
                    ent_loss, divergence = compute_tanh_flow_entropy_loss(
                        entropy_key, *inputs, vf_apply, params, vf_state, agent.use_latent_mirror,
                    )
                    return cfm + jnp.exp(p.log_alpha) * ent_loss, (vf_state, cfm, divergence)
                return cfm, (vf_state, cfm, divergence)

            (vf_loss, (vf_state, cfm, divergence)), vf_grad = jax.value_and_grad(velocity_loss, has_aux=True)(p.velocity_field)
            vf_updates, vf_opt = self.velocity_field_optim.update(vf_grad, opt.velocity_field)
            vf_params = optax.apply_updates(p.velocity_field, vf_updates)

            log_alpha, alpha_opt = p.log_alpha, opt.log_alpha
            if use_flow_entropy:
                entropy_estimate = ref_entropy + divergence
                alpha_grad = entropy_estimate - target_entropy_scale * agent.act_dim
                updates, alpha_opt = self.log_alpha_optim.update(alpha_grad, alpha_opt)
                log_alpha = jnp.clip(optax.apply_updates(log_alpha, updates), jnp.log(1e-5), jnp.log(1e-1))
                metrics.update(flow_entropy_estimate=entropy_estimate, alpha_ent=jnp.exp(log_alpha))
            if use_pos_filter:
                adjustment = 1e-2 * (target_ess_ratio - metrics["ess"] / num_particles)
                tau_ess = jnp.clip(tau_ess * jnp.exp(adjustment), 0.05, 10.0)

            sampled_action = agent.sample_latent_flow(
                action_key, (vf_params, ref_params, p.exp_prob), (vf_state, ref_state), obs,
            )[0]
            metrics.update(
                q1_loss=q1_loss, q2_loss=q2_loss, reference_gn_loss=ref_loss,
                reference_entropy=ref_entropy, velocity_field_loss=vf_loss,
                cfm_loss=cfm, tau_ess=tau_ess,
                action_saturation_rate=jnp.mean(jnp.abs(sampled_action) > 0.98),
            )
            params = FlowParams(
                q1, q2, optax.incremental_update(q1, p.target_q1, self.tau),
                optax.incremental_update(q2, p.target_q2, self.tau), vf_params, ref_params,
                q1_state, q2_state, vf_state, ref_state, log_alpha, p.exp_prob,
            )
            return AIOTrainState(params, FlowExpOptStates(q1_opt, q2_opt, vf_opt, ref_opt, alpha_opt), tau_ess), metrics

        self._implement_common_behavior(stateless_update, agent.get_action, agent.get_deterministic_action)

    def get_deterministic_action(self, obs):
        return np.asarray(self._get_deterministic_action(self.get_policy_params(), self.get_policy_state(), obs))

    def update(self, key, data):
        start = perf_counter()
        metrics, histograms = super().update(key, data)
        metrics["update_time_ms"] = (perf_counter() - start) * 1000.0
        return metrics, histograms
