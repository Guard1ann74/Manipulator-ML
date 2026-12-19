
import threading
import time

import mujoco
import mujoco.viewer
import numpy as np

MODEL_PATH = "scene.xml"
JOINT_NAMES = [f"joint{i}" for i in range(1, 7)]
ACTUATOR_NAMES = [f"a{i}" for i in range(1, 7)]


class AgileBotSimulation:
    def __init__(self, model_path=MODEL_PATH):
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        self.lock = threading.RLock()
        self.running = True
        self.viewer = None
        self.arm_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ACTUATOR_NAMES]
        self.grip_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "grip_left"),
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "grip_right")
        ]
        self.joint_qpos = [self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in
                           JOINT_NAMES]
        self.object_joints = {}
        for name in ("bottle", "cube"):
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name + "_free")
            self.object_joints[name] = self.model.jnt_qposadr[jid]
        self.home = np.array([0.0, -0.65, 1.25, 0.0, -0.6, 0.0])
        self.opening = 0.030
        self.set_arm(self.home)
        self.set_gripper(self.opening)
        mujoco.mj_forward(self.model, self.data)

    def set_arm(self, radians):
        values = np.asarray(radians, dtype=float)
        if values.shape != (6,):
            raise ValueError("Нужно передать ровно 6 углов.")
        with self.lock:
            for aid, value in zip(self.arm_ids, values):
                lo, hi = self.model.actuator_ctrlrange[aid]
                self.data.ctrl[aid] = np.clip(value, lo, hi)

    def set_gripper(self, opening):
        opening = float(np.clip(opening, 0.0, 0.035))
        with self.lock:
            self.data.ctrl[self.grip_ids[0]] = opening
            self.data.ctrl[self.grip_ids[1]] = opening

    def move_object(self, name, x, y, z):
        if name not in self.object_joints:
            raise ValueError("Можно перемещать bottle или cube.")
        with self.lock:
            adr = self.object_joints[name]
            self.data.qpos[adr:adr + 3] = [x, y, z]
            self.data.qvel[adr:adr + 6] = 0
            mujoco.mj_forward(self.model, self.data)

    def reset(self):
        with self.lock:
            mujoco.mj_resetData(self.model, self.data)
            self.set_arm(self.home)
            self.set_gripper(self.opening)
            mujoco.mj_forward(self.model, self.data)

    def step_loop(self):
        while self.running:
            with self.lock:
                mujoco.mj_step(self.model, self.data)
                if self.viewer is not None and self.viewer.is_running():
                    self.viewer.sync()
            if self.viewer is not None and not self.viewer.is_running():
                self.running = False
                break
            time.sleep(self.model.opt.timestep * 0.5)

    def start_viewer(self):
        self.viewer = mujoco.viewer.launch_passive(
            self.model,
            self.data,
            show_left_ui=False,
            show_right_ui=False
        )
        thread = threading.Thread(target=self.step_loop, daemon=True)
        thread.start()
        return thread


def print_help():
    print("""
Команды:
  help                         показать справку
  open                         открыть захват
  close                        закрыть захват
  joints q1 q2 q3 q4 q5 q6    задать 6 углов в градусах
  home                         вернуть суставы в стартовую конфигурацию
  move_object NAME X Y Z       переместить объект (метры, мировые координаты)
  reset                        сбросить симуляцию
  state                        показать текущие углы суставов
  quit                         завершить программу

Объекты: bottle, cube. Коробка box_B пока является статичной.
""")


def main():
    sim = AgileBotSimulation()
    try:
        thread = sim.start_viewer()
    except Exception as exc:
        print("Не удалось открыть окно MuJoCo:", exc)
        return
    print("AgileBot MuJoCo запущен. Введите help.")
    print_help()
    try:
        while sim.running:
            try:
                line = input("AgileBot> ").strip()
            except EOFError:
                break
            if not line:
                continue
            parts = line.split()
            cmd = parts[0].lower()
            try:
                if cmd == "help":
                    print_help()
                elif cmd == "open":
                    sim.set_gripper(0.030);
                    print("Захват открыт.")
                elif cmd == "close":
                    sim.set_gripper(0.0);
                    print("Команда закрытия захвата отправлена.")
                elif cmd == "home":
                    sim.set_arm(sim.home);
                    print("Установлена стартовая конфигурация.")
                elif cmd == "joints":
                    if len(parts) != 7: raise ValueError("Формат: joints q1 q2 q3 q4 q5 q6")
                    sim.set_arm(np.deg2rad([float(v) for v in parts[1:]]))
                    print("Целевые углы суставов обновлены.")
                elif cmd == "move_object":
                    if len(parts) != 5: raise ValueError("Формат: move_object NAME X Y Z")
                    sim.move_object(parts[1], *map(float, parts[2:]))
                    print(f"{parts[1]} перемещён в заданную позицию.")
                elif cmd == "reset":
                    sim.reset();
                    print("Симуляция сброшена.")
                elif cmd == "state":
                    with sim.lock:
                        vals = [np.rad2deg(sim.data.qpos[a]) for a in sim.joint_qpos]
                    print("Углы суставов, градусы:", " ".join(f"{v:.1f}" for v in vals))
                elif cmd in ("quit", "exit"):
                    break
                else:
                    print("Неизвестная команда. Введите help.")
            except Exception as exc:
                print("Ошибка:", exc)
    finally:
        sim.running = False
        if sim.viewer is not None:
            sim.viewer.close()
        thread.join(timeout=2.0)
        print("Симуляция завершена.")


if __name__ == "__main__":
    main()
