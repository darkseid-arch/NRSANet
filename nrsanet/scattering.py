"""CPU Harris-Laplace points, core-region clustering and intensity GMM priors."""
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, distance_transform_edt
from scipy.special import logsumexp, softmax
from sklearn.mixture import GaussianMixture


@dataclass
class ScatteringConfig:
    scales: tuple = (1., 2., 3.)
    harris_k: float = .05
    point_fraction: float = .01
    max_points: int = 384
    epsilon: float = .08
    min_points: int = 3
    components: int = 2
    max_samples: int = 4096

    def __post_init__(self):
        if min(self.scales) <= 0 or not 0 < self.point_fraction <= 1 or self.epsilon <= 0:
            raise ValueError("Invalid scattering scale, threshold or neighborhood")
        if min(self.max_points, self.min_points, self.components, self.max_samples) < 1:
            raise ValueError("Scattering counts must be positive")

    def to_dict(self):
        return asdict(self)


def fit_gmm(values, components=2):
    values = np.asarray(values, dtype=np.float64).reshape(-1, 1)
    if not len(values):
        raise ValueError("Cannot fit a template to an empty class")
    if len(values) < 2 or np.var(values) < 1e-8:
        return {"weights": [1.], "means": [float(values.mean())], "variances": [max(float(values.var()), 1e-4)]}
    count = min(components, len(np.unique(values)))
    model = GaussianMixture(count, covariance_type="diag", reg_covar=1e-4, random_state=0, max_iter=100).fit(values)
    order = np.argsort(model.means_.ravel())
    return {"weights": model.weights_[order].tolist(), "means": model.means_.ravel()[order].tolist(),
            "variances": model.covariances_.ravel()[order].tolist()}


def log_density(model, values):
    values = np.asarray(values, dtype=np.float64).reshape(-1, 1)
    means, variances = np.asarray(model["means"]), np.asarray(model["variances"])
    log_parts = np.log(np.maximum(model["weights"], 1e-12))-.5*(np.log(2*np.pi*variances)+(values-means)**2/variances)
    return logsumexp(log_parts, axis=1)


def mixture_kl(left, right):
    # Deterministic numerical KL on the calibrated [0,1] intensity domain.
    grid = (np.arange(256)+.5)/256
    lp, lq = log_density(left, grid), log_density(right, grid)
    p = softmax(lp)
    return float(np.maximum(0, np.sum(p*((lp-logsumexp(lp))-(lq-logsumexp(lq))))))


def harris_laplace(gray, config):
    responses, laplacians = [], []
    for scale in config.scales:
        dx = gaussian_filter(gray, scale, order=(0, 1))
        dy = gaussian_filter(gray, scale, order=(1, 0))
        xx = scale*scale*gaussian_filter(dx*dx, 1.5*scale)
        yy = scale*scale*gaussian_filter(dy*dy, 1.5*scale)
        xy = scale*scale*gaussian_filter(dx*dy, 1.5*scale)
        responses.append(xx*yy-xy*xy-config.harris_k*(xx+yy)**2)
        laplacians.append(np.abs(scale*scale*(gaussian_filter(gray, scale, order=(2, 0))+gaussian_filter(gray, scale, order=(0, 2)))))
    response, laplace = np.stack(responses), np.stack(laplacians)
    selected = (response == maximum_filter(response, size=(1, 3, 3), mode="nearest")) & (response > max(float(response.max())*config.point_fraction, 0))
    selected &= laplace >= maximum_filter(laplace, size=(3, 1, 1), mode="nearest")
    score = np.where(selected, response, 0).max(axis=0)
    y, x = np.nonzero(score)
    order = np.argsort(-score[y, x], kind="stable")[:config.max_points]
    return np.stack((y[order], x[order]), axis=1), score


def core_clusters(points, size, epsilon=.08, min_points=3):
    if not len(points):
        return np.zeros(0, np.int64)
    normalized = points/np.array(size)[None]
    neighbors = np.sqrt(((normalized[:, None]-normalized[None])**2).sum(-1)) <= epsilon
    core = neighbors.sum(1) >= min_points
    labels = np.full(len(points), -1, np.int64)
    cluster = 0
    for i in np.flatnonzero(core):
        if labels[i] >= 0:
            continue
        stack = [int(i)]
        labels[i] = cluster
        while stack:
            current = stack.pop()
            for other in np.flatnonzero(neighbors[current] & core & (labels < 0)):
                labels[other] = cluster
                stack.append(int(other))
        cluster += 1
    return labels


class ScatteringPrior:
    def __init__(self, num_classes, templates=None, config=None):
        self.num_classes = num_classes
        self.config = config or ScatteringConfig()
        self.templates = templates
        if templates is not None and len(templates["models"]) != num_classes:
            raise ValueError("Scattering template class count differs from the model")

    def __call__(self, image):
        image = np.asarray(image, dtype=np.float64)
        if image.ndim != 3 or image.shape[2] != 3 or not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
            raise ValueError("Scattering inputs must be finite HxWx3 arrays calibrated to [0,1]")
        gray = image.mean(axis=2)
        points, response = harris_laplace(gray, self.config)
        labels = core_clusters(points, gray.shape, self.config.epsilon, self.config.min_points)
        strength = gaussian_filter(response/max(float(response.max()), 1e-12), 2.)
        strength /= max(float(strength.max()), 1e-12)
        models = self.templates["models"] if self.templates is not None else None
        if models is None:
            probabilities = np.full((self.num_classes, *gray.shape), 1/self.num_classes)
        else:
            scores = np.stack([log_density(model, gray.ravel()).reshape(gray.shape) for model in models])
            probabilities = softmax(scores, axis=0)
            # Nearest-core regions provide intensity distributions for mixture KL matching.
            if np.any(labels >= 0):
                seeds = np.zeros(gray.shape, bool)
                for point, label in zip(points, labels):
                    if label >= 0:
                        seeds[tuple(point)] = True
                _, nearest = distance_transform_edt(~seeds, return_indices=True)
                seed_labels = np.full(gray.shape, -1, np.int64)
                for point, label in zip(points, labels):
                    if label >= 0:
                        seed_labels[tuple(point)] = label
                regions = seed_labels[nearest[0], nearest[1]]
                for label in np.unique(labels[labels >= 0]):
                    region = regions == label
                    values = gray[region]
                    values = values[::max(1, int(np.ceil(len(values)/self.config.max_samples)))]
                    fitted = fit_gmm(values, self.config.components)
                    confidence = softmax(-np.array([mixture_kl(fitted, model) for model in models]))
                    probabilities[:, region] = .5*probabilities[:, region]+.5*confidence[:, None]
        return np.concatenate((strength[None], probabilities), axis=0).astype(np.float32)


def fit_templates(samples, num_classes, config=None):
    config = config or ScatteringConfig()
    values = [[] for _ in range(num_classes)]
    for image, mask in samples:
        intensity = np.asarray(image).mean(-1)
        for label in range(num_classes):
            points = intensity[mask == label]
            if len(points):
                values[label].append(points[::max(1, int(np.ceil(len(points)/config.max_samples)))])
    models = []
    for label, parts in enumerate(values):
        if not parts:
            raise ValueError(f"Training template has no pixels for class {label}")
        points = np.concatenate(parts)
        points = points[::max(1, int(np.ceil(len(points)/config.max_samples)))]
        models.append(fit_gmm(points, config.components))
    return {"version": 1, "num_classes": num_classes, "models": models, "domain": "calibrated_intensity_[0,1]"}
