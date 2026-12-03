"""Camera geometry for the offline Reality View experiment (metres, RGB)."""
import numpy as np


def intrinsics(height, width, hfov_degrees=79.):
    f = width / (2 * np.tan(np.deg2rad(hfov_degrees) / 2))
    return np.array([[f, 0, (width-1)/2], [0, f, (height-1)/2], [0, 0, 1]], np.float64)


def transform_between(world_from_source, world_from_target):
    return np.linalg.inv(world_from_target) @ world_from_source


def project(points, k):
    points = np.asarray(points, np.float64)
    image = points @ np.asarray(k).T
    valid = np.isfinite(image).all(-1) & (image[..., 2] > 1e-6)
    xy = np.full(points.shape[:-1]+(2,), np.nan)
    xy[valid] = image[valid, :2] / image[valid, 2:3]
    return xy, valid


def reproject(rgb, depth, k_source, target_from_source, k_target=None, valid=None):
    """Forward point splat with nearest-pixel z buffer. Holes remain unknown.

    Both cameras use right/down/forward axes. Depth is optical-axis z, not range.
    No interpolation across depth discontinuities or hole completion is performed.
    """
    h, w = depth.shape
    k_target = k_source if k_target is None else k_target
    yy, xx = np.indices((h, w))
    rays = np.stack([xx, yy, np.ones_like(xx)], -1) @ np.linalg.inv(k_source).T
    points = rays * depth[..., None]
    transformed = points @ target_from_source[:3, :3].T + target_from_source[:3, 3]
    uv, good = project(transformed, k_target)
    good &= np.isfinite(depth) & (depth > .01) & (depth < 10.)
    if valid is not None:
        good &= np.asarray(valid, bool)
    pixels = np.rint(np.nan_to_num(uv, nan=-1e6)).astype(np.int64)
    good &= (pixels[..., 0] >= 0) & (pixels[..., 0] < w) & (pixels[..., 1] >= 0) & (pixels[..., 1] < h)
    source = np.flatnonzero(good)
    dest = pixels.reshape(-1, 2)[source]
    z = transformed[..., 2].ravel()[source]
    order = np.argsort(z, kind='stable')
    source, dest, z = source[order], dest[order], z[order]
    linear = dest[:, 1]*w + dest[:, 0]
    _, first = np.unique(linear, return_index=True)
    chosen, linear, z = source[first], linear[first], z[first]
    out = np.zeros((h*w, rgb.shape[-1]), rgb.dtype)
    out[linear] = rgb.reshape(h*w, -1)[chosen]
    out_depth = np.zeros(h*w, np.float32)
    out_depth[linear] = z
    mask = np.zeros(h*w, bool)
    mask[linear] = True
    return out.reshape(h, w, -1), out_depth.reshape(h, w), mask.reshape(h, w)


def rotate_image(rgb, k, rotation):
    """Independent inverse homography sampler, used to audit intrinsics."""
    from scipy.ndimage import map_coordinates
    h, w = rgb.shape[:2]
    yy, xx = np.indices((h, w))
    rays = np.stack([xx, yy, np.ones_like(xx)], -1) @ np.linalg.inv(k).T
    source_rays = rays @ rotation
    uv, valid = project(source_rays, k)
    valid &= (uv[..., 0] >= 1) & (uv[..., 0] < w-2) & (uv[..., 1] >= 1) & (uv[..., 1] < h-2)
    coords = np.stack([np.nan_to_num(uv[..., 1]), np.nan_to_num(uv[..., 0])])
    out = np.stack([map_coordinates(rgb[..., c].astype(float), coords, order=1, mode='constant') for c in range(3)], -1)
    return out, valid
