"""Procedural cup asset sized for the OMX gripper.

The paper cup that ships with the omx_dual task (paper_cup_hollow.usda) is 15.5 cm tall and
uses a raw triangle mesh for collision. PhysX cannot use a triangle mesh on a dynamic body, so
that cup can only ever be kinematic -- it can receive a cube but never be picked up.

This builds the cup from convex pieces instead: one cylinder for the floor and N thin boxes
arranged in a ring for the wall. Every piece is convex, so the cup can be a normal dynamic
rigid body that the gripper squeezes and lifts.

The root prim sits at the centre of the cup's floor, so `root_pos_w` of the RigidObject is the
bottom-centre of the cup.
"""

from __future__ import annotations

import math
from pathlib import Path

ASSET_DIR = Path(__file__).resolve().parent / "data" / "cup"


def cup_usda(outer_radius: float, height: float, wall: float, floor: float, segments: int,
             com_z: float | None = None) -> str:
    # Wall boxes are centred on the mid-wall radius. Their tangential length is the chord at
    # the OUTER radius plus a little overlap, so neighbouring boxes close the ring with no gap
    # a cube corner could slip through.
    r_mid = outer_radius - wall / 2.0
    chord = 2.0 * outer_radius * math.tan(math.pi / segments) * 1.02
    wall_h = height - floor

    parts = []
    parts.append(f'''
    def Cylinder "Floor" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {{
        uniform token axis = "Z"
        double height = {floor:.6f}
        double radius = {outer_radius:.6f}
        double3 xformOp:translate = (0, 0, {floor / 2.0:.6f})
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }}''')
    for i in range(segments):
        ang = 2.0 * math.pi * i / segments
        x, y = r_mid * math.cos(ang), r_mid * math.sin(ang)
        parts.append(f'''
    def Cube "Wall_{i:02d}" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {{
        double size = 1
        double3 xformOp:translate = ({x:.6f}, {y:.6f}, {floor + wall_h / 2.0:.6f})
        float3 xformOp:rotateXYZ = (0, 0, {math.degrees(ang):.4f})
        float3 xformOp:scale = ({wall:.6f}, {chord:.6f}, {wall_h:.6f})
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ", "xformOp:scale"]
    }}''')

    # A weighted base: put the centre of mass low so a cup held at mid-body hangs below the
    # finger axis like a pendulum and rights itself, instead of sitting at neutral balance and
    # staying at whatever tilt the grasp left it at.
    com = "" if com_z is None else f"\n    point3f physics:centerOfMass = (0, 0, {com_z:.6f})"
    return f'''#usda 1.0
(
    defaultPrim = "Cup"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "Cup" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
)
{{{com}{"".join(parts)}
}}
'''


def make_cup(outer_radius: float = 0.028, height: float = 0.065, wall: float = 0.003,
             floor: float = 0.004, segments: int = 16, com_z: float | None = None) -> str:
    """Write the cup USDA (cached by its dimensions) and return its path."""
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    com_tag = "" if com_z is None else f"_com{com_z * 1000:.0f}"
    name = f"cup_r{outer_radius * 1000:.0f}_h{height * 1000:.0f}_w{wall * 1000:.1f}_s{segments}{com_tag}.usda"
    path = ASSET_DIR / name
    text = cup_usda(outer_radius, height, wall, floor, segments, com_z)
    if not path.exists() or path.read_text() != text:
        path.write_text(text)
    return str(path)


if __name__ == "__main__":
    print(make_cup())
