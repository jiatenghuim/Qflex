import jax
import jax.numpy as jnp
from jax.scipy.special import erf


def symlog(x):
    return jnp.sign(x) * jnp.log1p(jnp.abs(x))


def symexp(x):
    # The positive branch supplies the derivative of 1 at zero.
    return jnp.where(x >= 0, jnp.expm1(x), -jnp.expm1(-x))


class SymlogHLGauss:
    def __init__(self, num_bins=101, v_min=-10.0, v_max=10.0, sigma_ratio=0.75):
        self.num_bins = num_bins
        self.v_min = v_min
        self.v_max = v_max
        bin_width = (v_max - v_min) / (num_bins - 1)
        self.sigma = sigma_ratio * bin_width
        self.centers = jnp.linspace(v_min, v_max, num_bins)
        self.edges = jnp.linspace(v_min - 0.5 * bin_width, v_max + 0.5 * bin_width, num_bins + 1)

    def logits_to_value(self, logits):
        expected_symlog = jnp.sum(jax.nn.softmax(logits, axis=-1) * self.centers, axis=-1)
        return symexp(expected_symlog)

    def value_to_probs(self, target_value):
        y = jnp.clip(symlog(target_value), self.v_min, self.v_max)[..., None]
        cdf = 0.5 * (1.0 + erf((self.edges - y) / (jnp.sqrt(2.0) * self.sigma)))
        probs = cdf[..., 1:] - cdf[..., :-1]
        return probs / (jnp.sum(probs, axis=-1, keepdims=True) + 1e-8)

    def cross_entropy_loss(self, logits, target_value):
        targets = jax.lax.stop_gradient(self.value_to_probs(target_value))
        return -jnp.mean(jnp.sum(targets * jax.nn.log_softmax(logits, axis=-1), axis=-1))
