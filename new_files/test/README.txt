GBT C16A — MuJoCo MJCF conversion

Files:
- GBT_C16A.xml: MuJoCo model with six revolute joints, joint limits, position actuators, link meshes, and inertial properties copied from the supplied URDF.
- meshes/*.STL: original collision meshes from the URDF package.

Run from this directory:
  python main.py

Install MuJoCo first:
  pip install mujoco

Notes:
- The supplied URDF contains six revolute joints and seven link meshes (base + links 1..6).
- Mesh dimensions are already expressed in metres.
- STL collision meshes are used for rendering and collision geometry in this first conversion. Mesh collision in MuJoCo uses convex collision geometry; inspect contacts carefully for detailed concave shapes.
- Gripper: DH-Robotics AG-160-95-W-S, from AG-160-95-W-S_DH-Robotics-.step. Mounted on link6 flange (z=0.0425). Meshes in meshes/gripper/ (mm, scaled 0.001). Fixed housing plus two slide fingers (gripper_left, gripper_right), closing stroke 0..0.0475 m each, position actuators act_gripper_left/right. Controls 6-7 are the fingers.
- Joint velocity limits are not yet enforced by this initial MJCF conversion; the source URDF reports zero velocity for joint4, which needs clarification before assigning a meaningful limit.
