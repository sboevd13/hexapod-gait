import math
import time

import numpy as np
import mujoco
import mujoco.viewer


# ============================================================
# ASYMMETRIC SPIDER GALLOP
#
# Это НЕ ускоренный tripod.
#
# Tripod здесь используется только как "топология" перекрывающейся
# опоры:
#
#   диагональная цепь A: FL -> MR -> BL
#   диагональная цепь B: FR -> ML -> BR
#
# Но ноги внутри цепи НЕ синхронны.
# Каждая нога имеет свою фазу и проходит собственный цикл:
#
#   1) поздняя опора / силовой толчок назад-вниз
#   2) резкий отрыв
#   3) сильное складывание вверх-назад
#   4) большой мах далеко вперёд
#   5) вытягивание вниз и ловля земли
#   6) длинная опорная дуга назад
#
# Поэтому по корпусу проходит "волна" контактов и толчков.
# ============================================================


# ============================================================
# Геометрия реальной ноги, см
# ============================================================

L0 = 5.1
L1 = 6.5
L2 = 12.1

# Не командуем ногу точно в геометрическую сингулярность.
# 0.10 см = 1 мм запаса от внутренней/внешней границы IK.
IK_MARGIN_CM = 0.10


# ============================================================
# Ноги
# ============================================================

FL = 0
ML = 1
BL = 2
FR = 3
MR = 4
BR = 5

LEG_NAMES = [
    "FL",
    "ML",
    "BL",
    "FR",
    "MR",
    "BR",
]

LEG_YAW_DEG = [
    45.0,
    90.0,
    135.0,
    -45.0,
    -90.0,
    -135.0,
]

# В текущем leg.xml q1 правых ног имеет противоположную ось.
Q1_SIGN = [
    1.0,
    1.0,
    1.0,
    -1.0,
    -1.0,
    -1.0,
]


# ============================================================
# ГЛАВНЫЕ НАСТРОЙКИ
# ============================================================

# Базовая длина ноги.
HOME_X_CM = 11.5

# Общая скорость цикла.
# Это не "ускоренный tripod": скорость задаёт скорость волны,
# а не синхронное переключение групп.
CYCLE_TIME = 1.55

# Первые секунды — обычная стойка.
SETTLE_TIME = 1.5

# Потом робот приподнимается.
RAISE_TIME = 0.9

# Контроллер.
CONTROL_PERIOD = 0.020

# MG996R ~ 0.14 с / 60° @ 6 V.
SERVO_SPEED_RAD_S = math.radians(60.0) / 0.14


# ============================================================
# АСИММЕТРИЯ ФАЗ
#
# Это ключевой момент.
#
# Ноги не двигаются попарно и не стартуют одновременно.
#
# Сначала идёт диагональная "волна":
#   FL -> MR -> BL
#
# Затем другая:
#   FR -> ML -> BR
#
# Но интервалы специально НЕ равномерные.
# ============================================================

PHASE_OFFSET = {
    FL: 0.00,
    MR: 0.115,
    BL: 0.245,

    FR: 0.485,
    ML: 0.605,
    BR: 0.755,
}


# ============================================================
# РОЛИ НОГ
#
# Передние:
#   - самый большой мах вперёд;
#   - ловят корпус.
#
# Средние:
#   - длинная опора;
#   - сильный вертикальный "vault";
#   - стабилизируют корпус.
#
# Задние:
#   - самый сильный горизонтальный толчок.
# ============================================================

ROLE = {
    FL: "front",
    FR: "front",

    ML: "middle",
    MR: "middle",

    BL: "back",
    BR: "back",
}


# ============================================================
# Амплитуды ПО КАЖДОЙ НОГЕ
#
# Здесь нет симметричных пар с одинаковым движением.
# Даже левая/правая нога одной роли немного отличаются.
# ============================================================

LEG_PARAMS = {
    FL: {
        "front_x": 7.3,
        "back_x": -4.2,
        "air_z": -4.1,
        "ground_z": -10.0,
        "push_z": -10.7,
        "coil_x": -3.2,
    },

    MR: {
        "front_x": 5.2,
        "back_x": -5.3,
        "air_z": -4.5,
        "ground_z": -10.8,
        "push_z": -11.7,
        "coil_x": -3.7,
    },

    BL: {
        "front_x": 4.8,
        "back_x": -6.5,
        "air_z": -4.6,
        "ground_z": -11.1,
        "push_z": -12.0,
        "coil_x": -4.2,
    },

    FR: {
        "front_x": 6.8,
        "back_x": -4.5,
        "air_z": -4.3,
        "ground_z": -10.1,
        "push_z": -10.9,
        "coil_x": -3.0,
    },

    ML: {
        "front_x": 5.5,
        "back_x": -5.0,
        "air_z": -4.4,
        "ground_z": -10.7,
        "push_z": -11.6,
        "coil_x": -3.5,
    },

    BR: {
        "front_x": 5.0,
        "back_x": -6.2,
        "air_z": -4.6,
        "ground_z": -11.2,
        "push_z": -12.0,
        "coil_x": -4.0,
    },
}


# ============================================================
# Локальный цикл ОДНОЙ ноги
#
# phase = 0..1
#
# 0.00..0.52  STANCE
# 0.52..1.00  SWING
#
# Важное отличие от обычного tripod:
# фазы у всех ног разные, поэтому количество опорных ног
# постоянно меняется и толчки перекрываются.
# ============================================================

STANCE_END = 0.52

# Внутри stance:
# 0.00..0.68 — длинный проход назад
# 0.68..1.00 — силовое вытяжение / toe-off
STANCE_PUSH_START = 0.68

# Внутри swing:
# 0.00..0.23 — отрыв и складывание назад-вверх
# 0.23..0.68 — большой мах вперёд
# 0.68..1.00 — вытягивание вниз для ловли земли
SWING_COIL_END = 0.23
SWING_REACH_END = 0.68


# ============================================================
# Интерполяция
# ============================================================

def clamp01(x):
    return max(0.0, min(1.0, x))


def smooth(x):
    x = clamp01(x)
    return x * x * (3.0 - 2.0 * x)


def smoother(x):
    x = clamp01(x)
    return x * x * x * (x * (x * 6.0 - 15.0) + 10.0)


def lerp(a, b, t):
    return a + (b - a) * t


# ============================================================
# IK
# ============================================================

def inverse_kinematics(x, y, z):

    gamma = math.atan2(y, x)

    x0 = L0 * math.cos(gamma)
    y0 = L0 * math.sin(gamma)

    dx = x - x0
    dy = y - y0

    horizontal = math.hypot(dx, dy)
    L3 = math.hypot(horizontal, z)

    # Геометрические пределы двухзвенного участка femur+tibia.
    geometric_min = abs(L2 - L1)
    geometric_max = L1 + L2

    # Рабочий диапазон оставляем на 1 мм дальше от сингулярностей.
    safe_min = geometric_min + IK_MARGIN_CM
    safe_max = geometric_max - IK_MARGIN_CM

    # Если траектория чуть вышла из рабочей области, не роняем
    # весь контроллер. Проецируем точку на ближайшую допустимую
    # окружность в плоскости femur/tibia.
    #
    # Это сохраняет направление ноги и только немного меняет
    # её радиальную длину.
    if L3 < safe_min or L3 > safe_max:

        if L3 < 1e-9:
            raise ValueError("IK: L3 почти равен нулю")

        clipped_L3 = float(
            np.clip(
                L3,
                safe_min,
                safe_max
            )
        )

        scale = clipped_L3 / L3

        dx *= scale
        dy *= scale
        z *= scale

        horizontal = math.hypot(dx, dy)
        L3 = math.hypot(horizontal, z)

    cos_alpha = (
        L1 * L1 + L3 * L3 - L2 * L2
    ) / (
        2.0 * L1 * L3
    )

    cos_beta = (
        L1 * L1 + L2 * L2 - L3 * L3
    ) / (
        2.0 * L1 * L2
    )

    cos_alpha = float(np.clip(cos_alpha, -1.0, 1.0))
    cos_beta = float(np.clip(cos_beta, -1.0, 1.0))

    alpha = (
        math.acos(cos_alpha)
        + math.atan2(z, horizontal)
    )

    beta = math.acos(cos_beta)

    q0 = gamma
    q1 = alpha
    q2 = -(math.pi - beta)

    return q0, q1, q2


# ============================================================
# Body-forward -> локальная IK ноги
# ============================================================

def leg_target(leg_index, forward_cm, z_cm):

    yaw = math.radians(
        LEG_YAW_DEG[leg_index]
    )

    x = (
        HOME_X_CM
        + forward_cm * math.cos(yaw)
    )

    y = (
        -forward_cm * math.sin(yaw)
    )

    q0, q1, q2 = inverse_kinematics(
        x,
        y,
        z_cm
    )

    q0 *= Q1_SIGN[leg_index]

    return np.array(
        [q0, q1, q2],
        dtype=float
    )


# ============================================================
# Небольшая индивидуальная "пружина" ног.
#
# Она не меняет фазовый рисунок, но делает движение менее
# механически одинаковым. Частота привязана к локальной фазе.
# ============================================================

def micro_extension(leg, phase):

    if ROLE[leg] == "front":
        amp = 0.18
    elif ROLE[leg] == "middle":
        amp = 0.28
    else:
        amp = 0.22

    return amp * math.sin(
        2.0 * math.pi * phase
        + 0.7 * leg
    )


# ============================================================
# ТРАЕКТОРИЯ ОДНОЙ НОГИ
# ============================================================

def leg_trajectory(leg, phase):

    p = LEG_PARAMS[leg]

    front_x = p["front_x"]
    back_x = p["back_x"]

    air_z = p["air_z"]
    ground_z = p["ground_z"]
    push_z = p["push_z"]

    coil_x = p["coil_x"]


    # ========================================================
    # STANCE
    #
    # Нога стоит на земле и проходит большой путь:
    # далеко впереди -> далеко позади.
    #
    # Конец stance — настоящий силовой толчок назад-вниз.
    # ========================================================

    if phase < STANCE_END:

        s = phase / STANCE_END

        if s < STANCE_PUSH_START:

            local = smoother(
                s / STANCE_PUSH_START
            )

            # Длинная опорная дуга.
            forward = lerp(
                front_x,
                back_x * 0.72,
                local
            )

            # В начале контакта нога слегка "принимает" корпус,
            # затем снова разгибается.
            compression = (
                0.45
                * math.sin(math.pi * local)
            )

            z = (
                ground_z
                + compression
                + micro_extension(leg, phase)
            )

            state = "STANCE"

        else:

            local = smoother(
                (s - STANCE_PUSH_START)
                / (1.0 - STANCE_PUSH_START)
            )

            # Последняя часть — ещё сильнее назад.
            forward = lerp(
                back_x * 0.72,
                back_x,
                local
            )

            # И вниз: это выраженное вытягивание ноги.
            z = lerp(
                ground_z,
                push_z,
                local
            )

            state = "POWER PUSH"

        return forward, z, state


    # ========================================================
    # SWING
    # ========================================================

    s = (
        (phase - STANCE_END)
        / (1.0 - STANCE_END)
    )


    # --------------------------------------------------------
    # 1. COIL
    #
    # После толчка нога не просто поднимается.
    # Она резко складывается вверх и назад.
    # --------------------------------------------------------

    if s < SWING_COIL_END:

        local = smoother(
            s / SWING_COIL_END
        )

        forward = lerp(
            back_x,
            coil_x,
            local
        )

        z = lerp(
            push_z,
            air_z,
            local
        )

        return forward, z, "COIL"


    # --------------------------------------------------------
    # 2. WHIP / REACH
    #
    # Большой мах от задней сложенной позиции
    # далеко вперёд.
    # --------------------------------------------------------

    if s < SWING_REACH_END:

        local = smoother(
            (s - SWING_COIL_END)
            / (
                SWING_REACH_END
                - SWING_COIL_END
            )
        )

        forward = lerp(
            coil_x,
            front_x,
            local
        )

        # В середине маха стопа поднимается ещё чуть выше.
        extra_lift = (
            0.55
            * math.sin(math.pi * local)
        )

        z = (
            air_z
            + extra_lift
        )

        return forward, z, "WHIP"


    # --------------------------------------------------------
    # 3. CATCH
    #
    # Нога уже далеко впереди и вытягивается вниз.
    # Это именно "ловля" земли, а не обычное опускание.
    # --------------------------------------------------------

    local = smoother(
        (s - SWING_REACH_END)
        / (1.0 - SWING_REACH_END)
    )

    forward = front_x

    z = lerp(
        air_z,
        ground_z,
        local
    )

    return forward, z, "CATCH"


# ============================================================
# Начальные стойки
# ============================================================

LOW_STAND_Z = -8.5

# Высокая стойка перед бегом.
# Перед чуть короче, зад чуть длиннее -> лёгкий наклон вперёд.
RAISED_Z = {
    FL: -9.7,
    FR: -9.8,

    ML: -10.4,
    MR: -10.5,

    BL: -11.0,
    BR: -11.1,
}


def stand_targets(z_by_leg):

    targets = np.zeros(18)

    for leg in range(6):

        if isinstance(z_by_leg, dict):
            z = z_by_leg[leg]
        else:
            z = z_by_leg

        q = leg_target(
            leg,
            0.0,
            z
        )

        base = leg * 3
        targets[base:base + 3] = q

    return targets


# ============================================================
# Gait targets
# ============================================================

def gait_targets(run_time):

    global_phase = (
        (run_time % CYCLE_TIME)
        / CYCLE_TIME
    )

    targets = np.zeros(18)
    states = []

    for leg in range(6):

        phase = (
            global_phase
            + PHASE_OFFSET[leg]
        ) % 1.0

        forward, z, state = (
            leg_trajectory(
                leg,
                phase
            )
        )

        q = leg_target(
            leg,
            forward,
            z
        )

        base = leg * 3
        targets[base:base + 3] = q

        states.append(state)

    return targets, states


# ============================================================
# Servo rate limit
# ============================================================

def move_towards(
    current,
    target,
    max_speed,
    dt
):

    max_delta = max_speed * dt

    return current + np.clip(
        target - current,
        -max_delta,
        max_delta
    )


# ============================================================
# MuJoCo
# ============================================================

model = mujoco.MjModel.from_xml_path(
    "leg.xml"
)

data = mujoco.MjData(model)

if model.nu != 18:
    raise RuntimeError(
        f"Ожидалось 18 actuator, найдено {model.nu}"
    )


# ============================================================
# Ctrlrange
# ============================================================

def clip_ctrl(target):

    result = target.copy()

    for actuator_id in range(model.nu):

        if model.actuator_ctrllimited[
            actuator_id
        ]:

            lo, hi = (
                model.actuator_ctrlrange[
                    actuator_id
                ]
            )

            result[actuator_id] = np.clip(
                result[actuator_id],
                lo,
                hi
            )

    return result


# ============================================================
# Начальные actuator targets
# ============================================================

for actuator_id in range(model.nu):

    joint_id = int(
        model.actuator_trnid[
            actuator_id,
            0
        ]
    )

    qadr = int(
        model.jnt_qposadr[
            joint_id
        ]
    )

    data.ctrl[actuator_id] = (
        data.qpos[qadr]
    )


target_ctrl = data.ctrl.copy()


body_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_BODY,
    "body"
)


# ============================================================
# Pitch корпуса
# ============================================================

def body_pitch_deg():

    w, x, y, z = (
        data.xquat[body_id]
    )

    value = 2.0 * (
        w * y - z * x
    )

    value = float(
        np.clip(
            value,
            -1.0,
            1.0
        )
    )

    return math.degrees(
        math.asin(value)
    )


# ============================================================
# Target по времени
# ============================================================

low_targets = stand_targets(
    LOW_STAND_Z
)

raised_targets = stand_targets(
    RAISED_Z
)


def calculate_targets(t):

    # --------------------------------------------------------
    # Обычная стойка
    # --------------------------------------------------------

    if t < SETTLE_TIME:

        return (
            clip_ctrl(
                low_targets
            ),
            ["SETTLE"] * 6
        )


    # --------------------------------------------------------
    # Подъём корпуса перед стартом.
    # --------------------------------------------------------

    if t < (
        SETTLE_TIME
        + RAISE_TIME
    ):

        s = smoother(
            (
                t - SETTLE_TIME
            ) / RAISE_TIME
        )

        targets = (
            low_targets
            + (
                raised_targets
                - low_targets
            ) * s
        )

        return (
            clip_ctrl(targets),
            ["RAISE"] * 6
        )


    # --------------------------------------------------------
    # Асинхронная бегущая волна.
    # --------------------------------------------------------

    run_time = (
        t
        - SETTLE_TIME
        - RAISE_TIME
    )

    targets, states = gait_targets(
        run_time
    )

    return (
        clip_ctrl(targets),
        states
    )


# ============================================================
# Start
# ============================================================

mujoco.mj_forward(
    model,
    data
)


print()
print("====================================================")
print("ASYMMETRIC SPIDER GALLOP")
print("====================================================")
print("Это НЕ синхронный tripod.")
print()
print("Диагональная волна A:")
print("    FL -> MR -> BL")
print()
print("Диагональная волна B:")
print("    FR -> ML -> BR")
print()
print("Но каждая нога движется отдельно.")
print("Каждая имеет:")
print("    long stance")
print("    POWER PUSH")
print("    COIL")
print("    WHIP")
print("    CATCH")
print()
print(f"Cycle time: {CYCLE_TIME:.2f} s")
print("====================================================")
print()


# ============================================================
# Simulation
# ============================================================

with mujoco.viewer.launch_passive(
    model,
    data
) as viewer:

    last_control_time = (
        -CONTROL_PERIOD
    )

    last_print_time = -1.0

    states = ["SETTLE"] * 6

    while viewer.is_running():

        wall_start = time.time()

        sim_time = data.time


        # ----------------------------------------------------
        # Верхний controller 50 Hz
        # ----------------------------------------------------

        if (
            sim_time - last_control_time
            >= CONTROL_PERIOD
        ):

            last_control_time = sim_time

            target_ctrl, states = (
                calculate_targets(
                    sim_time
                )
            )


        # ----------------------------------------------------
        # Ограничение скорости MG996R
        # ----------------------------------------------------

        data.ctrl[:] = move_towards(
            data.ctrl,
            target_ctrl,
            SERVO_SPEED_RAD_S,
            model.opt.timestep
        )


        # ----------------------------------------------------
        # Физика
        # ----------------------------------------------------

        mujoco.mj_step(
            model,
            data
        )

        viewer.sync()


        # ----------------------------------------------------
        # Диагностика
        # ----------------------------------------------------

        if (
            data.time - last_print_time
            >= 0.20
        ):

            last_print_time = data.time

            pos = data.xpos[
                body_id
            ]

            vx = float(
                data.qvel[0]
            )

            vz = float(
                data.qvel[2]
            )

            pitch = body_pitch_deg()

            max_torque = float(
                np.max(
                    np.abs(
                        data.actuator_force
                    )
                )
            )

            # Коротко показываем текущую фазу каждой ноги.
            state_text = " ".join(
                f"{LEG_NAMES[i]}:{states[i][:4]}"
                for i in range(6)
            )

            print(
                f"t={data.time:5.2f}  "
                f"x={pos[0]:+.3f}  "
                f"z={pos[2]:+.3f}  "
                f"vx={vx:+.2f}  "
                f"vz={vz:+.2f}  "
                f"pitch={pitch:+.1f}deg  "
                f"T={max_torque:.3f}Nm  "
                f"con={data.ncon}  "
                f"{state_text}"
            )


        # ----------------------------------------------------
        # Real-time
        # ----------------------------------------------------

        elapsed = (
            time.time()
            - wall_start
        )

        remaining = (
            model.opt.timestep
            - elapsed
        )

        if remaining > 0:
            time.sleep(
                remaining
            )