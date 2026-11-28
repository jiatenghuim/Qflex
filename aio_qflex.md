# AIO-QFlex 工程落地与快速验证实施方案

本文档面向 [LNSGroup/Qflex](https://github.com/LNSGroup/Qflex) 官方代码仓库，提供 **AIO-QFlex（Affine-Invariant Optimistic Mirror Flow Exploration）** 的完整代码修改方案、渐进式验证流程、消融开关设计与调参排错手册。目标是**不破坏原版 `qflex` 代码**，以最小改动快速跑出对比实验曲线，先用实验数据验证 Idea 的有效性，再决定后续理论补全与大规模实验。

## 1. 快速验证策略（先跑信号，再做全量）

为避免一次性引入过多改动导致难以定位问题，建议按 **3 个阶段**推进，全程使用同一套开关参数控制：

| 阶段 | 启用的模块 | 验证目标 | 建议环境（最快出信号） |
| :--- | :--- | :--- | :--- |
| **Stage 0（基线）** | 原版 `--alg qflex` | 跑通环境并锁定同硬件/同 seed 基线曲线 | `h1-run-v0` (5M), `myoLegWalk-v0` (20M) |
| **Stage 1（MVP）** | 隐空间 `tanh` 镜像流 + 仿射不变协方差预条件 $M_{\text{AI}}$ + 乐观 $Q_{\text{UCB}}$ + 正改进门控加权 CFM | 验证**核心探索流机制**能否在标准高维任务与病态缩放任务上直接超越原版 | `h1-run-v0`, `myoLegWalk-v0`, `myoLegWalk-v0`（异构缩放压力测试） |
| **Stage 2（完整版）** | Stage 1 + `tanh`-修正闭式流熵 $\mathcal{L}_{\text{ent}}$ + Critic 流策略 TD Target + 源策略矩对齐 | 验证稀疏/多模态场景下的防坍塌增益，以及是否能将 Euler 步数从 20 压到 8–10 步 | `myoHandPenTwirlRandom-v0`, `h1-balance_simple-v0`, `OstrichRun-v1`, `MS700Locomotion-v1` |

**推荐硬件验证顺序**：先在 `h1-run-v0`（$|\mathcal{A}|=19$，约 20–30 分钟出明显曲线）做 30 分钟烟雾测试与超参 sanity check，确认无 NaN、无速度退化后，立即上 `myoLegWalk-v0`（$|\mathcal{A}|=80$，约 50 分钟）做 3 个随机种子（`100, 200, 300`）的正式对比。

## 2. 仓库文件改动清单（非破坏性接入）

| 文件路径 | 操作类型 | 改动内容说明 |
| :--- | :--- | :--- |
| `relax/utils/flow_matching.py` | **增量新增函数** | 新增 `simple_euler_latent`（隐空间无裁剪积分）与 `sample_aio_bn_fn`（隐空间采样再统一 `tanh`）。 |
| `relax/network/flow.py` | **增量新增方法** | 新增 `evaluate_reference_latent` 与 `create_aio_flow_net`，暴露高斯源分布的预激活隐变量 `z0`。 |
| `relax/algorithm/aio_qflex.py` | **新建文件** | 从 `relax/algorithm/flow_exp.py` 复制改造，实现 `AIOQFlex` 类及所有模块开关。 |
| `scripts/train.py` | **少量修改** | 注册 `--alg aio_qflex` 及其命令行超参数与消融开关。 |
| `envs/action_scale_wrapper.py` | **新建文件（可选）** | 20 行 Gymnasium Wrapper，用于构造异构执行器缩放压力测试环境。 |

## 3. 分步代码实施方案

### Step 1：扩展 `relax/utils/flow_matching.py`

在原文件末尾新增隐空间 Euler 积分器与采样函数。与原版 `simple_euler` 的核心区别在于：**流演化在无界隐空间 $\boldsymbol{z} \in \mathbb{R}^{|\mathcal{A}|}$ 中进行，移除 `dx.clip(-1/dt, 1/dt)` 的生硬裁剪，仅在终点 $t=1$ 统一施加 `jnp.tanh` 映射回 $(-1, 1)^{|\mathcal{A}|}$**。

```python
# 追加到 relax/utils/flow_matching.py

def simple_euler_latent(func, z0, t, obs):
    """无界隐空间 Euler 积分器，不在速度场强行 clip。"""
    dt = t[1] - t[0]

    def body_fn(z, ti):
        dz = func(obs, z, ti)
        # 仅做极大值防数值溢出保护，不破坏边界附近真实速度方向
        dz = jnp.clip(dz, -20.0, 20.0)
        z_next = z + dt * dz
        return z_next, z_next

    _, flow = jax.lax.scan(body_fn, z0, t[:-1])
    return flow  # shape: (num_timesteps, ..., act_dim)


def sample_aio_bn_fn(
    key,
    obs,
    velocity_field_apply,
    velocity_field_params,
    velocity_field_state,
    reference_dist_apply,
    reference_gn_params,
    reference_gn_state,
    num_timesteps: int = 10,
    is_training: bool = False,
):
    """从源高斯策略采样隐变量 z0，在隐空间积分得到 z1，再 tanh 得到合法动作 a1。"""
    (mean, std), _ = reference_dist_apply(
        reference_gn_params, reference_gn_state, obs, is_training=is_training
    )
    eps = jax.random.normal(key, shape=mean.shape)
    z0 = mean + std * eps
    # 防止极端初始化导致 tanh 梯度饱和
    z0 = jnp.clip(z0, -5.0, 5.0)

    t = jnp.linspace(0.0, 1.0, num_timesteps + 1)

    def vf(o, z, ti):
        t_batch = jnp.broadcast_to(ti, o.shape[:-1] + (1,))
        v, _ = velocity_field_apply(
            velocity_field_params,
            velocity_field_state,
            o,
            z,
            t_batch,
            is_training=is_training,
        )
        return v

    flow_z = simple_euler_latent(vf, z0, t, obs)
    z1 = flow_z[-1]
    a1 = jnp.tanh(z1)
    a0 = jnp.tanh(z0)
    return a1, a0, z1, z0
```

> **对接核对点**：请核对原仓库 `velocity_field_apply` 的参数顺序（是 `(params, state, obs, x, t, is_training=...)` 还是 `(params, state, t, obs, x, ...)`），保持与 `relax/network/flow.py` 中原 `sample_bn_fn` 一致即可。

### Step 2：扩展 `relax/network/flow.py`

在 `FlowNet`（或新建子类 `AIOFlowNet`）中新增 `evaluate_reference_latent` 方法，用于在 `AIOQFlex` 训练时同时拿到**未经过 `tanh` 的隐变量 `z`** 与 **经过 `tanh` 的动作 `a`**，且不影响原版 `FlowNet` 的任何调用。

```python
# 在 relax/network/flow.py 的 FlowNet 类中新增以下方法，或在底部新增 create_aio_flow_net

def evaluate_reference_latent(self, key, reference_gn_params, reference_gn_state, obs, is_training=False):
    """返回源高斯在隐空间的样本 z、动作 a=tanh(z)、均值与标准差，以及更新后的 BN state。"""
    (mean, std), new_state = self.reference_gn(
        reference_gn_params, reference_gn_state, obs, is_training=is_training
    )
    eps = jax.random.normal(key, shape=mean.shape)
    z = jnp.clip(mean + std * eps, -5.0, 5.0)
    a = jnp.tanh(z)
    # 带 tanh Jacobian 修正的对数概率（用于日志监控或源策略熵诊断）
    logp_z = -0.5 * (((z - mean) / (std + 1e-6)) ** 2 + 2.0 * jnp.log(std + 1e-6) + jnp.log(2.0 * jnp.pi))
    logp_a = jnp.sum(logp_z - jnp.log(1.0 - a ** 2 + 1e-6), axis=-1)
    return z, a, logp_a, mean, std, new_state


def sample_latent_flow(self, key, params, state, obs, num_timesteps=None, is_training=False):
    """供 Critic TD Target 与环境交互调用的隐空间流采样。"""
    steps = self.num_timesteps if num_timesteps is None else num_timesteps
    a1, a0, z1, z0 = sample_aio_bn_fn(
        key=key,
        obs=obs,
        velocity_field_apply=self.velocity_field,
        velocity_field_params=params.velocity_field,
        velocity_field_state=state.velocity_field,
        reference_dist_apply=self.reference_gn,
        reference_gn_params=params.reference_gn,
        reference_gn_state=state.reference_gn,
        num_timesteps=steps,
        is_training=is_training,
    )
    return a1, a0, z1, z0
```

在 `AIOFlowNet.get_action` 与 `get_deterministic_action` 中：
- `get_action`：调用 `sample_latent_flow`，仍可保留 `exp_prob` 混合（建议先设 `exp_prob=1.0` 纯流交互，验证最干净）。
- `get_deterministic_action`：支持多粒子 best-of-$M$ 或直接从 `mean`（不加 `eps`）出发做确定性 ODE 积分（比原版固定 `key(0)` 采样更稳定、方差更低）。

### Step 3：新建 `relax/algorithm/aio_qflex.py`

从 `relax/algorithm/flow_exp.py` 复制一份命名为 `aio_qflex.py`，将类重命名为 `AIOQFlex`，并按下面 4 个核心块替换对应逻辑。所有模块均通过初始化参数开关控制，方便一键做消融。

#### 3.1 算法配置开关（`__init__` 参数）

```python
class AIOQFlex(FlowExp):  # 或独立继承 Algorithm，复制 FlowExp 骨架
    def __init__(
        self,
        agent,
        params,
        # --- 原版 QFLEX 参数 ---
        gamma: float = 0.99,
        lr: float = 3e-4,
        grad_step_num: int = 20,
        grad_step_size: float = 1e-2,
        # --- AIO-QFlex 核心超参数 ---
        num_particles: int = 8,          # 并行粒子数 K (远小于 |A|)
        beta_opt: float = 0.5,           # 乐观不确定性系数: Q_ucb = mean(Q) + beta_opt * std(Q)
        lambda_precond: float = 1e-2,    # 协方差预条件器正则项: M_AI = Cov(Z) + lambda * I
        tau_lang: float = 1e-4,          # 各向异性 Langevin 扩散温度 (Stage 1 可先试 1e-4 或 0)
        target_ess_ratio: float = 0.5,   # 目标有效样本量比例 ESS* = ratio * K
        init_tau_ess: float = 1.0,       # 初始加权温度
        alpha_ent_init: float = 1e-3,    # 闭式流熵拉格朗日乘子初值
        target_entropy_scale: float = -0.5,  # 目标熵系数: H_bar = scale * act_dim
        src_align_weight: float = 0.05,  # 源策略向流末端矩对齐权重
        # --- 模块消融开关 (便于逐项验证) ---
        use_latent_mirror: bool = True,
        use_affine_precond: bool = True,
        use_optimistic_ucb: bool = True,
        use_pos_filter: bool = True,
        use_flow_entropy: bool = False,   # Stage 1 设 False, Stage 2 设 True
        use_flow_td_target: bool = False, # Stage 1 设 False, Stage 2 设 True
        td_flow_steps: int = 5,           # Critic TD target 使用的轻量 ODE 步数
    ):
        ...
```

#### 3.2 核心块 A：隐空间多粒子仿射不变乐观流构造（替代原 `q_flow_construction`）

这段代码是整个 Idea 的心脏，复杂度严格为 $O(K |\mathcal{A}|)$，不构造任何 $|\mathcal{A}| \times |\mathcal{A}|$ 矩阵，可无缝扩展到 `MS-Human-700`（700 维）。

```python
def construct_aio_flow(
    key,
    obs,                 # shape: (B, obs_dim)
    z_init,              # shape: (B, K, act_dim)  从源高斯采样的 K 个隐空间粒子
    q1_apply, q2_apply,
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

    def q_potential_single(z_single, obs_single):
        """单个粒子的乐观价值势能（若启用镜像流则先经 tanh 映射到动作域）。"""
        a = jnp.tanh(z_single) if use_latent_mirror else jnp.clip(z_single, -1.0, 1.0)
        q1, _ = q1_apply(q1_params, q1_state, obs_single[None, :], a[None, :], is_training=False)
        q2, _ = q2_apply(q2_params, q2_state, obs_single[None, :], a[None, :], is_training=False)
        q1, q2 = q1.squeeze(), q2.squeeze()
        if use_optimistic_ucb:
            q_mean = 0.5 * (q1 + q2)
            q_std = 0.5 * jnp.abs(q1 - q2)
            return q_mean + beta_opt * q_std
        else:
            return jnp.minimum(q1, q2)

    # 对 (B, K, D) 向量化求值和求梯度
    grad_fn = jax.vmap(
        jax.vmap(jax.grad(q_potential_single, argnums=0), in_axes=(0, None)),
        in_axes=(0, 0),
    )
    val_fn = jax.vmap(
        jax.vmap(q_potential_single, in_axes=(0, None)),
        in_axes=(0, 0),
    )

    step_keys = jax.random.split(key, grad_step_num)

    def scan_step(z_curr, step_key):
        # z_curr: (B, K, D)
        g = grad_fn(z_curr, obs)  # (B, K, D)

        if use_affine_precond:
            # 1. 中心化粒子矩阵 dZ: (B, K, D)
            z_mean = jnp.mean(z_curr, axis=1, keepdims=True)
            dz = z_curr - z_mean

            # 2. 低秩协方差预条件: M_AI @ g_k = (1/K) * sum_j <dz_j, g_k> * dz_j + lambda * g_k
            # coeff[b, k, j] = <g[b, k], dz[b, j]>
            coeff = jnp.einsum("bkd,bjd->bkj", g, dz) / K
            precond_g = jnp.einsum("bkj,bjd->bkd", coeff, dz) + lambda_precond * g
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
                )
            else:
                noise = jax.random.normal(k1, shape=(B, K, D))
            z_next = z_next + jnp.sqrt(2.0 * eta_eff * tau_lang) * noise

        # 隐空间软边界防止 tanh 彻底梯度消失 (|z| <= 5 => |tanh(z)| <= 0.9999)
        if use_latent_mirror:
            z_next = jnp.clip(z_next, -5.0, 5.0)
        return z_next, None

    z_final, _ = jax.lax.scan(scan_step, z_init, step_keys)
    z_final = jax.lax.stop_gradient(z_final)

    # 计算初始与末端乐观价值，供正改进过滤与监控使用
    q_init = jax.lax.stop_gradient(val_fn(z_init, obs))    # (B, K)
    q_final = jax.lax.stop_gradient(val_fn(z_final, obs))  # (B, K)
    return z_final, q_init, q_final
```

#### 3.3 核心块 B：正改进门控 + ESS 自适应加权 CFM 损失

```python
def compute_weighted_cfm_loss(
    key,
    obs,                 # (B, obs_dim)
    z_init,              # (B, K, D)
    z_final,             # (B, K, D)
    q_init,              # (B, K)
    q_final,             # (B, K)
    tau_ess,             # 标量温度（自适应更新）
    velocity_field_apply,
    vf_params,
    vf_state,
    use_pos_filter: bool,
):
    B, K, D = z_init.shape
    delta_q = q_final - q_init  # (B, K)

    if use_pos_filter:
        pos_mask = delta_q > 0.0                                  # (B, K)
        has_pos = jnp.any(pos_mask, axis=-1, keepdims=True)       # (B, 1)

        # 仅在正改进粒子上做 softmax 归一化；全非正时退化为 stay target (z_final = z_init)
        masked_logits = jnp.where(pos_mask, delta_q / (tau_ess + 1e-6), -1e9)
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

    # 展平 (B, K, ...) -> (B*K, ...) 做标准 OT-CFM 回归
    t = jax.random.uniform(key, shape=(B, K, 1))
    z_t = (1.0 - t) * z_init + t * z_target
    v_target = z_target - z_init

    obs_rep = jnp.repeat(obs[:, None, :], K, axis=1).reshape(B * K, -1)
    z_t_flat = z_t.reshape(B * K, D)
    t_flat = t.reshape(B * K, 1)

    v_pred_flat, new_vf_state = velocity_field_apply(
        vf_params, vf_state, obs_rep, z_t_flat, t_flat, is_training=True
    )
    v_pred = v_pred_flat.reshape(B, K, D)

    per_particle_mse = jnp.mean((v_pred - v_target) ** 2, axis=-1)  # (B, K)
    cfm_loss = jnp.mean(jnp.sum(weights * per_particle_mse, axis=-1))

    metrics = {
        "cfm_loss": cfm_loss,
        "ess": ess,
        "pos_improve_ratio": jnp.mean(pos_mask.astype(jnp.float32)),
        "mean_delta_q": jnp.mean(delta_q),
        "flow_superiority_ratio": jnp.mean((jnp.max(q_final, axis=-1) > jnp.mean(q_init, axis=-1)).astype(jnp.float32)),
    }
    return cfm_loss, new_vf_state, (obs_rep, z_t_flat, t_flat), metrics
```

**ESS 温度 `tau_ess` 自适应更新**（无需调参，直接放在每次 update 末尾）：
```python
target_ess = self.target_ess_ratio * self.num_particles
# ESS 过大说明权重太均匀（温度太高）-> 降低 tau_ess；过小说明太集中 -> 提高 tau_ess
log_tau_ess = jnp.log(tau_ess) + 1e-2 * (target_ess - ess) / self.num_particles
tau_ess = jnp.clip(jnp.exp(log_tau_ess), 0.05, 10.0)
```

#### 3.4 核心块 C：`tanh`-修正 Hutchinson 闭式流熵（Stage 2 开启）

利用 `jax.jvp` 单次前向传播即可无偏估计散度 $\nabla_{\boldsymbol{z}} \cdot \boldsymbol{v}_w$，复杂度严格 $O(|\mathcal{A}|)$，并附带 FMER Proposition 1 的边界密度畸变修正项 $-2\langle \tanh(\boldsymbol{z}_t), \boldsymbol{v}_w \rangle$：

```python
def compute_tanh_flow_entropy_loss(
    key,
    obs_flat,      # (B*K, obs_dim) —— 为提速可只取前 B 个样本计算
    z_t_flat,      # (B*K, D)
    t_flat,        # (B*K, 1)
    velocity_field_apply,
    vf_params,
    vf_state,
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
    div_a = div_z - tanh_corr                                          # 动作空间瞬时熵增

    # 最大化动作空间熵 => 最小化 -div_a
    ent_loss = -jnp.mean(div_a)
    return ent_loss, jnp.mean(div_a)
```

最终速度场总损失为：
$$\mathcal{L}_{\text{total}}(w) = \mathcal{L}_{\text{W-CFM}}(w) + \alpha_{\text{ent}} \cdot \mathcal{L}_{\text{ent}}(w)$$
若 `use_flow_entropy=True`，可用对偶梯度更新 $\log \alpha_{\text{ent}}$（保持在 $[10^{-5}, 10^{-1}]$ 之间，避免早期熵项压过 CFM 回归）。

#### 3.5 核心块 D：Critic 流目标修复与源策略矩对齐（Stage 2 开启）

1. **Critic TD Target**：当 `use_flow_td_target=True` 时，将原 `flow_exp.py` 中用 `evaluate_reference` 采样 `next_action` 的一行，替换为调用 `self.agent.sample_latent_flow(key, params, state, next_obs, num_timesteps=self.td_flow_steps, is_training=False)` 得到的 `a1`（注意 `stop_gradient`），即可消除 Critic 评估 $\pi^{(0)}$ 而非 $\pi^{(1)}$ 的错配。
2. **源高斯策略更新**：在原 `L_ref = E[-min(Q1, Q2)]` 基础上，加入轻量矩对齐项，让源高斯均值 $\mu_\theta(\boldsymbol{s})$ 温和追踪加权后的流末端均值 $\bar{\boldsymbol{z}}_w = \sum_k w_k \boldsymbol{z}_k^{(1)}$：
   $$\mathcal{L}_{\text{ref}}(\theta) = \mathbb{E}\big[-\min(Q_1, Q_2)(\boldsymbol{s}, \tanh(\boldsymbol{z}^{(0)}))\big] + \lambda_{\text{align}} \mathbb{E}\big[\|\mu_\theta(\boldsymbol{s}) - \mathrm{sg}(\bar{\boldsymbol{z}}_w)\|_2^2\big]$$
   （建议 $\lambda_{\text{align}} = 0.05$，既缩短流传输距离、减少 ODE 所需步数，又不会压垮源策略探索多样性。）

### Step 4：在 `scripts/train.py` 注册 `--alg aio_qflex`

在 `scripts/train.py` 的参数解析器中新增以下参数：

```python
parser.add_argument("--num_flow_particles", type=int, default=8)
parser.add_argument("--beta_opt", type=float, default=0.5)
parser.add_argument("--lambda_precond", type=float, default=1e-2)
parser.add_argument("--tau_lang", type=float, default=1e-4)
parser.add_argument("--use_latent_mirror", type=int, default=1)
parser.add_argument("--use_affine_precond", type=int, default=1)
parser.add_argument("--use_optimistic_ucb", type=int, default=1)
parser.add_argument("--use_pos_filter", type=int, default=1)
parser.add_argument("--use_flow_entropy", type=int, default=0)
parser.add_argument("--use_flow_td_target", type=int, default=0)
parser.add_argument("--td_flow_steps", type=int, default=5)
parser.add_argument("--src_align_weight", type=float, default=0.05)
```

在算法实例化分支中添加 `elif args.alg == "aio_qflex":`，传入上述参数初始化 `create_aio_flow_net` 与 `AIOQFlex`。

### Step 5（可选但强烈推荐）：异构执行器缩放压力测试 Wrapper

为了在**1 小时内直观验证仿射不变预条件器 $M_{\text{AI}}$ 的不可替代性**，可在 `envs/action_scale_wrapper.py` 新建如下 Wrapper，并在 `scripts/train.py` 加一个 `--hetero_action_scale` 开关：

```python
import numpy as np
import gymnasium as gym

class HeterogeneousActionScaleWrapper(gym.ActionWrapper):
    """模拟肌肉最大等长力/力臂跨数量级差异的病态条件数环境。"""
    def __init__(self, env, min_scale=0.1, max_scale=1.0, seed=42):
        super().__init__(env)
        rng = np.random.default_rng(seed)
        dim = env.action_space.shape[0]
        # 对数均匀分布的不同执行器敏感度
        self.scales = np.exp(rng.uniform(np.log(min_scale), np.log(max_scale), size=dim)).astype(np.float32)

    def action(self, act):
        return np.clip(act * self.scales, self.action_space.low, self.action_space.high)
```

在此环境下，原版 QFLEX（$M = I$）的欧氏梯度会被高敏感度维度主导，收敛明显变慢；而启用 `use_affine_precond=1` 的 AIO-QFlex 应保持几乎无损的学习曲线。

## 4. 实验运行命令与消融矩阵

### 4.1 快速烟雾测试与 Stage 1 MVP 对比（Unitree H1 & MyoLeg）

```bash
export XLA_FLAGS='--xla_gpu_deterministic_ops=true'
export CUDA_VISIBLE_DEVICES=0
export MUJOCO_GL=egl
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# 1. 基线: 原版 QFLEX (Unitree H1-Run, 约 20-30 min)
.venv/relax_humanoidbench/bin/python scripts/train.py \
  --alg qflex --env h1-run-v0 --seed 100 --total_step 5000000 --num_vec_envs 70

# 2. Stage 1 MVP: AIO-QFlex (先关熵和流TD, 测核心流改造)
.venv/relax_humanoidbench/bin/python scripts/train.py \
  --alg aio_qflex --env h1-run-v0 --seed 100 --total_step 5000000 --num_vec_envs 70 \
  --diffusion_steps 10 --num_flow_particles 8 --beta_opt 0.5 --lambda_precond 1e-2 --tau_lang 1e-4 \
  --use_flow_entropy 0 --use_flow_td_target 0

# 3. Stage 2 Full: AIO-QFlex 完整版 (MyoLeg-Walk, 80 维过驱动核心验证)
.venv/relax_myosuite/bin/python scripts/train.py \
  --alg aio_qflex --env myoLegWalk-v0 --seed 100 --total_step 20000000 --num_vec_envs 80 \
  --diffusion_steps 10 --num_flow_particles 8 --beta_opt 0.5 --lambda_precond 1e-2 --tau_lang 1e-4 \
  --use_flow_entropy 1 --use_flow_td_target 1 --td_flow_steps 5
```

### 4.2 最小消融矩阵（定位真实有效成分）

当 Stage 1/2 跑出正向增益后，在 `myoLegWalk-v0`（至少 3 seeds）运行以下 5 组一键消融：

| 消融组 | 修改的命令行参数 | 验证假设 |
| :--- | :--- | :--- |
| **w/o Mirror** | `--use_latent_mirror 0` | 隐空间 `tanh` 几何是否优于动作空间截断 |
| **w/o Affine Precond** | `--use_affine_precond 0` | 协方差预条件 $M_{\text{AI}}$ 是否在高维过驱动上带来加速 |
| **w/o Optimistic UCB** | `--use_optimistic_ucb 0 --tau_lang 0` | 乐观认知不确定性探索是否优于悲观确定性流 |
| **w/o Pos Filter** | `--use_pos_filter 0` | 正改进门控 + ESS 加权是否有效抑制早期错误梯度 |
| **w/o Flow Entropy & TD** | `--use_flow_entropy 0 --use_flow_td_target 0` | 闭式流熵与流 TD Target 修复的边际增益 |

## 5. 训练监控指标与排错调参手册

在 `AIOQFlex` 的 `metrics` 字典中务必记录以下 6 个指标，跑前 50 万步就能判断实现是否正确：

| 监控指标 | 健康范围 | 异常表现与针对性修复方案 |
| :--- | :--- | :--- |
| `pos_improve_ratio` | `0.55 ~ 0.95` | 若长期 `< 0.2`，说明 `grad_step_size` 过大导致越过 Q 峰，或 `beta_opt` 过大导致梯度噪声大；将 `grad_step_size` 降至 `5e-3` 或 `beta_opt` 降至 `0.2`。 |
| `ess` | 稳定贴近 `target_ess`（如 `4.0`） | 若一直掉到 `1.0`，说明 `tau_ess` 下限过低导致权重塌缩到单粒子，调高 `tau_ess` 下限至 `0.2`。 |
| `flow_superiority_ratio` | 随训练上升至 `0.85 ~ 1.0` | 若低于原版 QFlex，检查 `z_init` 和 `z_final` 是否在同一个隐空间坐标下计算 `v_target = z_final - z_init`。 |
| `cfm_loss` | 平滑下降并稳定 | 若在 Stage 2 开启 `use_flow_entropy=1` 后暴涨，说明 `alpha_ent` 过大压倒了流回归；将 `alpha_ent` 上限限制在 `1e-2` 并启用前 10 万步 warmup。 |
| `action_saturation_rate` | `mean(|a| > 0.98) < 0.3` | 若超过 `0.6` 说明隐空间 `z` 普遍推到 `±5` 边界导致梯度消失；将 `z` 软裁剪从 `5.0` 收紧到 `3.5` 或减小 `grad_step_size`。 |
| **单步训练耗时** | 应 $\le 1.3\times$ 原版 QFlex | 若明显变慢，检查是否在 `q_potential_single` 中对 `(B, K)` 做了 Python for 循环而非 `jax.vmap`，以及 `compute_tanh_flow_entropy_loss` 是否使用了子批 `B_sub` 采样。 |

## 6. Go / No-Go 实验判定标准

- **强 Go（直接锁定方向，进入理论完善与全基准实验）**：在 `myoLegWalk-v0` / `h1-run-v0` 上，AIO-QFlex 相比原版 QFlex **样本效率提升 $\ge 15\%$ 或最终回报显著更高**（3 seeds 均值无显著重叠），且在异构缩放或稀疏奖励压力测试中优势进一步扩大，同时 Euler 步数可从 20 降至 10 步推理更快。
- **部分有效（精准裁剪 Idea，做减法）**：若消融显示只有其中 2 个模块（例如 `隐空间镜像流 + 仿射不变预条件 + 正改进过滤`）贡献了 90% 增益，而 `闭式流熵` 或 `流 TD Target` 在密集奖励下引入额外方差，则果断剥离负增益模块，将论文叙事聚焦到**经实验验证真正有效**的最小核心机制上。
- **No-Go（快速止损与转向）**：若在 `myoLegWalk-v0`、异构缩放测试和稀疏奖励测试上均无法稳定超过原版 QFlex，优先排查（1）BatchRenorm 在多粒子 `B*K` 拼接时是否改变了 batch 统计量分布（可将 `velocity_field` 改为 LayerNorm 或仅用 `B` 大小更新 BN）；（2）`Q_ucb` 的分歧度在双 Q 下是否噪声过大（尝试 $E=4$ 轻量 Q 集成或改用悲观 Q 配合纯各向异性 Langevin 探索）。
