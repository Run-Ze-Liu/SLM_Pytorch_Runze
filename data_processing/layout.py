"""Register a fixed beam layout to fitted camera peaks using a similarity transform."""
import numpy as np
from scipy.spatial import cKDTree


def _anchor_pairs(points, *, extent_count):
    """Choose long point-pair baselines without enumerating every pair on large grids."""
    if len(points) <= 16:
        anchors = points
    else:
        angles = np.arange(8)*np.pi/4
        projections = np.outer(points.real, np.cos(angles)) + np.outer(points.imag, np.sin(angles))
        anchors = points[np.unique(np.argsort(projections, axis=0)[-extent_count:])]
    left, right = np.triu_indices(len(anchors), 1)
    pairs = anchors[left], anchors[right]
    distance = abs(pairs[1]-pairs[0])
    useful = distance >= .35*distance.max()
    return pairs[0][useful], pairs[1][useful]


def _upper_left_pose(model, model_tree, factor, center):
    """Orient equivalent layouts by the camera position of the first beam ID."""
    origin = model.mean()
    offsets = model-origin
    radii = abs(offsets)
    pivot = radii.argmax()
    tolerance = 1e-9*radii[pivot]
    # A rotational symmetry must move this pivot to another point on its circle.
    candidates = np.flatnonzero(abs(radii-radii[pivot]) <= tolerance)
    mapped = factor*model + center
    upper_left = mapped.real.min() + 1j*mapped.imag.min()

    def orientation(rotation):
        first = factor*(origin + rotation*offsets[0]) + center
        return (round(abs(first-upper_left), 6), round(abs(np.angle(factor*rotation)), 12),
                round(first.real, 6), round(first.imag, 6))

    rotations = [1.+0j]
    for index in candidates:
        if index == pivot:
            continue
        rotation = (offsets[index]/radii[index]) / (offsets[pivot]/radii[pivot])
        rotated = origin + rotation*offsets
        distance, nearest = model_tree.query(np.column_stack((rotated.real, rotated.imag)))
        if distance.max() <= tolerance and len(np.unique(nearest)) == len(model):
            rotations.append(rotation)

    rotation = min(rotations, key=orientation)
    return factor*rotation, center + factor*(1-rotation)*origin


def fit_camera_layout(layout, peaks, match_radius):
    """Return the row/column matrix, translation, matched peak count and RMS in pixels.

    The input layout uses equal physical units on both axes. Its relative
    positions are preserved by a single positive scale and a rotation. Candidate
    transforms come from corresponding baselines, then use one-to-one nearest
    peak matches for least-squares refinement. Rotational symmetries of the
    input layout put the first beam ID as close to the camera's upper-left
    corner as possible while preserving the fitted geometry and input order.
    """
    if not np.isfinite(match_radius) or match_radius <= 0:
        raise ValueError('Match radius must be positive')
    layout, peaks = np.asarray(layout, dtype=float), np.asarray(peaks, dtype=float)
    if (min(len(layout), len(peaks)) < 2 or len(np.unique(layout, axis=0)) < 2
            or len(np.unique(peaks, axis=0)) < 2):
        raise ValueError('At least two distinct peaks are needed to fit the layout scale and rotation')
    model = layout[:, 0]+1j*layout[:, 1]
    camera = peaks[:, 0]+1j*peaks[:, 1]
    tree = cKDTree(peaks)
    model_tree = cKDTree(layout)
    spacing = model_tree.query(layout, k=2)[0][:, 1]
    spacing = np.median(spacing[spacing > 0])
    left, right = _anchor_pairs(model, extent_count=1)
    first, second = _anchor_pairs(camera, extent_count=2)
    starts, ends = np.r_[first, second], np.r_[second, first]
    scale = ((ends-starts)[None, :]/(right-left)[:, None]).ravel()
    shift = (starts[None, :] - scale.reshape(len(left), -1)*left[:, None]).ravel()

    sample = (model if len(model) <= 64 else np.random.default_rng(0).choice(model, 64, replace=False))
    scores = []
    for start in range(0, len(scale), 128):
        stop = start+128
        mapped = scale[start:stop, None]*sample + shift[start:stop, None]
        distance = tree.query(np.stack((mapped.real, mapped.imag), axis=-1))[0]
        limit = np.minimum(match_radius, .45*abs(scale[start:stop])*spacing)
        inside = distance <= limit[:, None]
        count = inside.sum(axis=1)
        error = np.where(inside, distance, 0.).sum(axis=1)/np.maximum(count, 1)
        scores.extend(zip(-count, np.round(error, 3), abs(np.angle(scale[start:stop])), range(start, start+len(count))))

    def pairs(factor, center):
        mapped = factor*model + center
        distance, nearest = tree.query(np.column_stack((mapped.real, mapped.imag)))
        ranked = np.argsort(distance)
        ranked = ranked[distance[ranked] <= min(match_radius, .45*abs(factor)*spacing)]
        _, exact = np.unique(nearest[ranked], return_index=True)
        indices = ranked[exact]
        return indices, nearest[indices], distance[indices]

    minimum = max(min(3, len(model)), int(np.ceil(min(len(model), len(camera))/2)))
    best = None
    for *_, index in sorted(scores)[:24]:
        factor, center = scale[index], shift[index]
        for _ in range(3):
            source, observed, _ = pairs(factor, center)
            if len(source) < 2:
                break
            a, b = model[source], camera[observed]
            difference = a-a.mean()
            norm = np.vdot(difference, difference).real
            if norm <= 0:
                break
            factor = np.vdot(difference, b-b.mean())/norm
            center = b.mean()-factor*a.mean()
        source, _, errors = pairs(factor, center)
        if len(source) >= minimum and abs(factor) > 0:
            rms = float(np.sqrt(np.mean(errors**2)))
            score = (-len(source), round(rms, 3), abs(np.angle(factor)))
            if best is None or score < best[0]:
                best = score, factor, center, len(source), rms

    if best is None:
        raise ValueError('Could not align enough distinct camera peaks with the target layout')
    _, factor, center, count, rms = best
    factor, center = _upper_left_pose(model, model_tree, factor, center)
    matrix = np.array([[factor.real, -factor.imag], [factor.imag, factor.real]])
    return matrix, np.array([center.real, center.imag]), count, rms
