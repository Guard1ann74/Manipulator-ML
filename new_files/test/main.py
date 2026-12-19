import time
import mujoco.viewer

model = mujoco.MjModel.from_xml_path("GBT_C16A.xml")
data = mujoco.MjData(model)

# Start
with mujoco.viewer.launch_passive(
        model,
        data,
        show_left_ui=False) as viewer:
    while viewer.is_running():
        step_start = time.time()
        mujoco.mj_step(model, data)
        viewer.sync()
        remaining = model.opt.timestep - (time.time() - step_start)
        if remaining > 0:
            time.sleep(remaining)
