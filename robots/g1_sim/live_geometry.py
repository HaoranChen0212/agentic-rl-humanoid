# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Map USD local bounds through exact physics body paths and live link poses."""

from __future__ import annotations

from itertools import product
from typing import Any

import numpy as np


def pose_matrix(pose: list[float]) -> np.ndarray:
    """Build a column-vector rigid transform from meters and a wxyz quaternion."""
    from scipy.spatial.transform import Rotation

    value = np.asarray(pose, dtype=float)
    if value.shape != (7,) or not np.isfinite(value).all():
        raise ValueError("Expected finite xyz/wxyz pose of length seven")
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(value[[4, 5, 6, 3]]).as_matrix()
    matrix[:3, 3] = value[:3]
    return matrix


def map_local_bounds(
    lower: list[float],
    upper: list[float],
    geometry_to_body: np.ndarray,
    live_pose: list[float],
) -> dict:
    """Transform all local bound corners, preserving rotation, scale and offset."""
    corners = np.array(list(product(*zip(lower, upper, strict=True))))
    local = np.c_[corners, np.ones(8)] @ np.asarray(geometry_to_body).T
    world = local @ pose_matrix(live_pose).T
    return {
        "bounds_corners_body_m": local[:, :3].tolist(),
        "bounds_corners_world_m": world[:, :3].tolist(),
        "aabb_min_world_m": world[:, :3].min(axis=0).tolist(),
        "aabb_max_world_m": world[:, :3].max(axis=0).tolist(),
    }


def live_body_poses(runtime: dict, env_id: int) -> dict[str, list[float]]:
    """Read exact tensor-view link paths and link-origin poses in one paused frame."""
    robot = runtime["robot"]
    paths = robot.root_physx_view.link_paths[env_id]
    poses = robot.data.body_link_state_w[env_id, :, :7].detach().cpu().tolist()
    result = dict(zip(paths, poses, strict=True))
    for name in runtime["success_state_assets"]:
        asset = runtime["env"].scene[name]
        path = asset.root_physx_view.prim_paths[env_id]
        if path in result:
            raise ValueError(f"Expected unique physics body path, found {path}")
        result[path] = asset.data.root_link_state_w[env_id, :7].detach().cpu().tolist()
    return result


def query_geometry(
    stage: Any,
    name_filter: str,
    max_results: int,
    prim_path: str,
    live_bodies: dict[str, list[float]] | None,
    control_frame: int | None,
) -> dict:
    """Resolve query roots and boundable descendants; unknown dynamics stay unknown.

    Bounds enclose authored geometry, including mesh extents. They are not contact
    shapes or continuous collision checks. Instance proxies are traversed explicitly.
    """
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    if type(max_results) is not int or not 1 <= max_results <= 100:
        raise ValueError("Expected integer max_results between 1 and 100")
    if prim_path and not prim_path.startswith("/"):
        raise ValueError("Expected absolute exact prim_path")
    if live_bodies is not None and control_frame is None:
        raise ValueError("Live geometry requires a control_frame")
    predicate = Usd.TraverseInstanceProxies()
    prims = list(Usd.PrimRange.Stage(stage, predicate))
    if prim_path:
        root = stage.GetPrimAtPath(prim_path)
        if not root:
            raise ValueError(f"Exact prim_path does not exist: {prim_path}")
        roots = [root]
    else:
        roots = [p for p in prims if name_filter.lower() in p.GetName().lower()]
    root_paths = [str(p.GetPath()) for p in roots]
    selected = [
        p
        for p in prims
        if p.IsA(UsdGeom.Boundable)
        and any(
            str(p.GetPath()) == r or str(p.GetPath()).startswith(r + "/")
            for r in root_paths
        )
    ]
    units = float(UsdGeom.GetStageMetersPerUnit(stage))
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"])
    transforms = UsdGeom.XformCache(Usd.TimeCode.Default())
    matches = []
    for prim in selected[:max_results]:
        path = str(prim.GetPath())
        body = prim
        while (
            body
            and not body.IsPseudoRoot()
            and not body.HasAPI(UsdPhysics.RigidBodyAPI)
        ):
            body = body.GetParent()
        body_path = str(body.GetPath()) if body and not body.IsPseudoRoot() else None
        record = {
            "prim_path": path,
            "name": prim.GetName(),
            "body_prim_path": body_path,
            "physics_body_ancestor": body_path is not None,
            "control_frame": control_frame,
            "geometry_kind": "authored_local_bound",
            "collision_shape": bool(prim.HasAPI(UsdPhysics.CollisionAPI)),
        }
        bounds = cache.ComputeUntransformedBound(prim).ComputeAlignedRange()
        if bounds.IsEmpty():
            record.update(status="unknown", reason="empty local geometry")
        elif body_path and (live_bodies is None or body_path not in live_bodies):
            record.update(status="unknown", reason="no exact live physics body mapping")
        else:
            geom_world = np.asarray(transforms.GetLocalToWorldTransform(prim)).T.copy()
            geom_world[:3, :] *= units
            if body_path:
                authored = Gf.Transform(transforms.GetLocalToWorldTransform(body))
                q = authored.GetRotation().GetQuat()
                pose = [
                    *(np.asarray(authored.GetTranslation()) * units),
                    q.GetReal(),
                    *q.GetImaginary(),
                ]
                geometry_to_body = np.linalg.inv(pose_matrix(pose)) @ geom_world
                live_pose = live_bodies[body_path]
                record.update(
                    status="live", source="physics_link_pose_with_local_USD_bound"
                )
            else:
                geometry_to_body = geom_world
                live_pose = [0, 0, 0, 1, 0, 0, 0]
                record.update(status="static_authored", source="USD_static_geometry")
            record.update(
                map_local_bounds(
                    list(bounds.GetMin()),
                    list(bounds.GetMax()),
                    geometry_to_body,
                    live_pose,
                )
            )
            record.update(
                geometry_to_body=geometry_to_body.tolist(),
                body_pose_world_m=live_pose,
                origin_world_m=(pose_matrix(live_pose) @ geometry_to_body)[
                    :3, 3
                ].tolist(),
            )
        matches.append(record)
    return {
        "matches": matches,
        "matched_count": len(selected),
        "truncated": len(selected) > max_results,
        "query": {
            "kind": "exact_prim_path" if prim_path else "name_filter",
            "value": prim_path or name_filter,
            "matched_roots": root_paths,
            "ambiguous_name": not prim_path and len(root_paths) > 1,
        },
        "name_filter": name_filter,
        "stage_meters_per_unit": units,
        "control_frame": control_frame,
        "source": "identified local bounds and live body poses",
        "collision_checked": False,
        "whole_sweep_certified": False,
        "unknown": [
            "contact",
            "collision cooking/margins",
            "whole swept clearance",
            "exact support surface",
        ],
    }
