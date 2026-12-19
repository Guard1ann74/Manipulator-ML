import mujoco.viewer
import mujoco

# Загрузка полигона
model = mujoco.MjModel.from_xml_path("polygon.xml")

# Координаты, скорости, положения звеньев
data = mujoco.MjData(model)

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        mujoco.mj_step(model, data)
        viewer.sync()
