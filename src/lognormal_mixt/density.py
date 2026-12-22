import numpy as np


MIXTURE_WEIGHTS = np.array([1 / 3, 1 / 3, 1 / 3])
MIXTURE_SHIFTS = np.array([0.4, 1.2, 2.4])
MIXTURE_LOG_MEANS = np.array([0.5, 1.1, 2.6])
MIXTURE_LOG_STANDARD_DEVIATIONS = np.array([0.2, 0.3, 0.2])
N_COMPONENTS = MIXTURE_WEIGHTS.size

# Finite interval used to evaluate squared Hellinger distance.
EVALUATION_INTERVAL = (0.0, 30.0)


class Density:
    """Fixed shifted-lognormal mixture used in the simulations."""

    evaluation_interval = EVALUATION_INTERVAL

    def evaluate(self, x):
        """Evaluate the mixture density at finite points."""
        x = np.asarray(x, dtype=float).ravel()
        if not np.all(np.isfinite(x)):
            raise ValueError("x must contain only finite values.")

        component_densities = np.zeros(
            (N_COMPONENTS, x.size), dtype=float,
        )
        for component_idx in range(N_COMPONENTS):
            component_densities[component_idx, :] = (
                self._shifted_lognormal_pdf(
                    x,
                    MIXTURE_SHIFTS[component_idx],
                    MIXTURE_LOG_MEANS[component_idx],
                    MIXTURE_LOG_STANDARD_DEVIATIONS[component_idx],
                )
            )

        return np.sum(
            component_densities * MIXTURE_WEIGHTS.reshape(-1, 1),
            axis=0,
        )

    def sample(self, n_samples, *, random_seed=910):
        """Draw and sort a reproducible sample from the mixture."""
        if isinstance(n_samples, bool) or not isinstance(
            n_samples, (int, np.integer)
        ):
            raise TypeError(
                "n_samples must be a positive integer; "
                f"received {n_samples!r}."
            )
        if n_samples <= 0:
            raise ValueError(
                "n_samples must be a positive integer; "
                f"received {n_samples!r}."
            )

        rng = np.random.default_rng(seed=random_seed)
        component_indices = rng.choice(
            N_COMPONENTS, size=n_samples, p=MIXTURE_WEIGHTS,
        )
        z = rng.standard_normal(size=n_samples)
        x = (
            MIXTURE_SHIFTS[component_indices]
            + np.exp(
                MIXTURE_LOG_MEANS[component_indices]
                + MIXTURE_LOG_STANDARD_DEVIATIONS[component_indices] * z
            )
        )
        return np.sort(x)

    @staticmethod
    def _shifted_lognormal_pdf(x, shift, log_mean, log_standard_deviation):
        density = np.zeros_like(x, dtype=float)
        in_support = x > shift
        shifted_x = x[in_support] - shift
        z = (
            (np.log(shifted_x) - log_mean) / log_standard_deviation
        )
        density[in_support] = (
            Density._standard_normal_pdf(z)
            / (log_standard_deviation * shifted_x)
        )
        return density

    @staticmethod
    def _standard_normal_pdf(z):
        return np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)
