import threading
import time
import mujoco
import mujoco.viewer
import numpy as np

MODEL_PATH = "scene.xml"
GRIP_OPEN = 0.030

HELP_TEXT = """
Команды:
  help                      — показать справку
  open / close              — открыть / закрыть захват
  joints q1 q2 q3 q4 q5 q6  — задать 6 углов суставов (в градусах)
  home                      — вернуть руку в стартовую позу
  move_object NAME X Y Z    — переместить объект (bottle или cube) в координаты X Y Z (м)
  state                     — показать текущие углы суставов (в градусах)
  reset                     — сбросить всю симуляцию
  quit                      — выйти
"""


class RobotSim:
    def __init__(self, xml_path=MODEL_PATH):
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.lock = threading.RLock()
        self.running = True
        self.viewer = None

        self.arm_actuators = [self.model.actuator(f"a{i}").id for i in range(1, 7)]
        self.grip_actuators = [
            self.model.actuator("grip_left").id,
            self.model.actuator("grip_right").id,
        ]
        self.joint_qpos_adr = [self.model.joint(f"joint{i}").qposadr for i in range(1, 7)]
        self.obj_qpos_adr = {
            name: self.model.joint(f"{name}_free").qposadr for name in ("bottle", "cube")
        }

        # Считываем позу home из XML (где первые 6 значений записаны в градусах) и переводим в радианы
        home_id = self.model.key("home").id
        self.home_qpos = self.model.key_qpos[home_id].copy()
        self.home_qpos[:6] = np.deg2rad(self.home_qpos[:6])

        self.home_ctrl = self.model.key_ctrl[home_id].copy()
        self.home_ctrl[:6] = np.deg2rad(self.home_ctrl[:6])

        self.reset()

    def set_arm(self, angles_rad):
        angles = np.asarray(angles_rad, dtype=float)
        if angles.shape != (6,):
            raise ValueError("Нужно ввести ровно 6 углов.")
        with self.lock:
            for aid, val in zip(self.arm_actuators, angles):
                lo, hi = self.model.actuator_ctrlrange[aid]
                self.data.ctrl[aid] = np.clip(val, lo, hi)

    def set_gripper(self, width):
        with self.lock:
            self.data.ctrl[self.grip_actuators] = np.clip(width, 0.0, 0.035)

    def move_object(self, name, x, y, z):
        if name not in self.obj_qpos_adr:
            raise ValueError("Доступные объекты: bottle, cube.")
        with self.lock:
            adr = self.obj_qpos_adr[name]
            self.data.qpos[adr : adr + 3] = [x, y, z]
            self.data.qvel[adr : adr + 6] = 0.0
            mujoco.mj_forward(self.model, self.data)

    def get_angles_deg(self):
        with self.lock:
            return np.rad2deg([self.data.qpos[adr] for adr in self.joint_qpos_adr])

    def reset(self):
        with self.lock:
            mujoco.mj_resetData(self.model, self.data)
            self.data.qpos[:] = self.home_qpos
            self.data.ctrl[:] = self.home_ctrl
            mujoco.mj_forward(self.model, self.data)

    def _physics_loop(self):
        while self.running and self.viewer.is_running():
            with self.lock:
                mujoco.mj_step(self.model, self.data)
                self.viewer.sync()
            time.sleep(self.model.opt.timestep * 0.5)
        self.running = False

    def start(self):
        self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
        threading.Thread(target=self._physics_loop, daemon=True).start()


def main():
    sim = RobotSim()
    try:
        sim.start()
    except Exception as exc:
        print(f"Ошибка запуска окна MuJoCo: {exc}")
        return

    print("Симуляция запущена.", HELP_TEXT)

    try:
        while sim.running:
            line = input("AgileBot> ").strip()
            if not line:
                continue

            cmd, *args = line.split()
            cmd = cmd.lower()

            try:
                if cmd == "help":
                    print(HELP_TEXT)
                elif cmd == "open":
                    sim.set_gripper(GRIP_OPEN)
                    print("Захват открыт.")
                elif cmd == "close":
                    sim.set_gripper(0.0)
                    print("Захват закрыт.")
                elif cmd == "home":
                    sim.set_arm(sim.home_ctrl[:6])
                    print("Робот возвращен в стартовую позу.")
                elif cmd == "joints":
                    if len(args) != 6:
                        raise ValueError("Формат: joints q1 q2 q3 q4 q5 q6")
                    sim.set_arm(np.deg2rad([float(a) for a in args]))
                    print("Углы обновлены.")
                elif cmd == "move_object":
                    if len(args) != 4:
                        raise ValueError("Формат: move_object NAME X Y Z")
                    sim.move_object(args[0], *[float(v) for v in args[1:]])
                    print(f"Объект {args[0]} перемещен.")
                elif cmd == "state":
                    angles = " ".join(f"{a:.1f}" for a in sim.get_angles_deg())
                    print(f"Текущие углы (°): {angles}")
                elif cmd == "reset":
                    sim.reset()
                    print("Симуляция сброшена.")
                elif cmd in ("quit", "exit"):
                    break
                else:
                    print("Неизвестная команда. Введите help.")
            except Exception as exc:
                print(f"Ошибка: {exc}")
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        sim.running = False
        if sim.viewer:
            sim.viewer.close()
        print("Симуляция завершена.")


if __name__ == "__main__":
    main()
