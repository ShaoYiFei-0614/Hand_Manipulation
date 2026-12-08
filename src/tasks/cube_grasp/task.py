# -*- coding: utf-8 -*-
"""Z1 + 悟机手 右手 抓取 6cm 方块：[122 维 critic 观测 / 26 维动作 / 8 项奖励]。

观测布局（critical obs, 122 维）：
    0:26    关节角
    26:52   关节速度
    52:67   5 指尖世界坐标
    67:70   方块位置
    70:74   方块四元数
    74:84   特权信息 [方块线速度3, 方块角速度3, 方块四元数(去符号)4]  <- actor 看不到
    84:110  上一步动作
    110:115 5 指接触标志
    115:118 腕位置
    118:122 腕四元数
actor 观测 = critical 去掉 [74:84] -> 112 维。
"""
import os

import mujoco
import numpy as np

from ..base_task import BaseTask
from ..registry import register

OBS_DIM = 122
PRIV_START = 74
PRIV_END = 84


def quat_angle(q1, q2):
    """两个 wxyz 四元数之间的测地角（弧度）。"""
    d = abs(float(np.dot(q1, q2)))
    return 2.0 * np.arccos(min(1.0, max(-1.0, d)))


def quat_mul(a, b):
    """Hamilton 积（wxyz），约定 q_total = a*b 表示先转 b 再转 a。"""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def mat_to_quat(m):
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.asarray(q, dtype=float)
    return q / np.linalg.norm(q)


def _cube_sym_quats():
    """立方体 24 个对称旋转（wxyz）：正方体在这些姿态下外观完全相同。"""
    import itertools
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            m = np.zeros((3, 3))
            for i, p in enumerate(perm):
                m[i, p] = signs[i]
            if np.linalg.det(m) > 0.5:
                out.append(mat_to_quat(m))
    return np.asarray(out)


CUBE_SYM_QUATS = _cube_sym_quats()


def quat_angle_sym(q, ref):
    """把 q 与 ref 之间在立方体 24 重对称下的最小测地角（弧度）。

    描述给的 goal quat [0.4930,-0.5069,-0.5068,0.4931] 是绕体对角线 120°，
    对正方体等价于单位旋转；不做对称归一化时出生点就有 2.09 rad 的固定罚分。
    """
    best = np.pi
    for s in CUBE_SYM_QUATS:
        best = min(best, quat_angle(quat_mul(q, s), ref))
    return float(best)


def quat_to_mat(q):
    w, x, y, z = q
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ])


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


@register("cube_grasp")
class CubeGraspTask(BaseTask):
    name = "cube_grasp"
    # 描述.txt 的 8 项 + grip（夹持分，默认系数 0）。max_height / cube_ofr 是参考实现里的可选附加项（configs/ref_run4.yaml 用），
    # 只有 reward 里显式给出对应键时才计算并计入 reward_names。
    reward_names = ["goal", "reach", "contact", "grip", "shape", "lift", "airborne", "move", "cube_move", "hand_pos"]

    # 参考实现 envs/reward.py 的系数表键名 -> 缺省值（配置里每项是长度 = 阶段数的数组）
    COEFF_DEFAULTS = {
        "r_goal_coeff": 1.0,
        "r_goal_height": 1.0,
        "r_goal_height_dead": 0.1,
        "r_goal_height_up": 0.5,
        "r_goal_height_mid": 0.12,
        "r_goal_height_slope": 25.0,
        "r_goal_height_gate_k": 40.0,
        "r_goal_height_zlow": 0.07,
        "r_goal_height_soft": 0.02,
        "r_goal_height_clip": 2.0,
        "r_goal_dead": 0.02,
        "r_reach_coeff": 1.0,
        "r_contact_coeff": 1.0,
        "r_contact_slope": 150.0,
        "r_grip_coeff": 0.0,
        "r_shape_coeff": 0.0,
        "r_lift_gate": 2.0,
        "r_lift_coeff": 1.0,
        "r_airborne_coeff": 1.0,
        "r_move_coeff": 1.0,
        "r_cube_coeff": 1.0,
        "r_hand_coeff": 1.0,
        "r_cube_ofr_distance": 0.3,
        "r_cube_ofr_coeff": 1.0,
        "r_maxHight_coeff": 1.0,
        "r_special_height": 0.0,
    }

    # ---------------------------------------------------------------- 初始化
    def __init__(self, robot_cfg, task_cfg=None):
        super().__init__(robot_cfg, task_cfg)
        cfg = self.cfg

        self.cube_cfg = dict(cfg.get("cube", {}))
        self.goal_cfg = dict(cfg.get("goal", {}))
        self.act_cfg = dict(cfg.get("action", {}))
        self.term_cfg = dict(cfg.get("termination", {}))
        self.reset_cfg = dict(cfg.get("reset", {}))
        self.stage_defs = list(cfg.get("stages", []))

        # 示范起始态课程：从示范轨迹的随机帧开始回合，让 PPO 直接落在"手指已在
        # 方块侧面/已闭合"的可达状态里，而不必靠奖励把手指从压顶引到侧面。
        self._demo = None
        dp = str(self.reset_cfg.get("demo_frames", "") or "")
        if dp:
            root = os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.dirname(os.path.abspath(__file__)))))
            path = dp if os.path.isabs(dp) else os.path.join(root, dp)
            if os.path.exists(path):
                z = np.load(path)
                self._demo = {k: z[k] for k in ("qpos", "qvel", "ema", "lasta")}
                print("[task] demo 起始态 %d 帧 <- %s" % (len(self._demo["qpos"]), path),
                      flush=True)
            else:
                print("[task] 未找到 demo_frames: %s" % path, flush=True)

        self.base_reward_cfg = dict(cfg.get("reward", {}))
        self.reward_cfg = dict(self.base_reward_cfg)
        # "压顶"与"夹住"同价是七轮实验共同卡点（doc/batch_plan.md §11）：
        # 打开本开关后，r_contact 只数"侧向"接触（|n_z|/|n| < GRIP_SIDE_DOT），压顶不计。
        # 默认 False ⇒ 历史口径逐位不变。
        self.contact_side_only = bool(self.base_reward_cfg.get("contact_side_only", False))
        # "贴着上面"与"夹在侧面"的另一半差异是接触点高度：noup2side 的侧向接触全在方块顶棱
        # 下方 1 cm 以内（rel z ≈ +0.020），抬起 2.8 mm 就翻落（doc/batch_plan.md §12.5）。
        # 打开本开关后，r_grip 的侧向权重再乘 clip((half - rel_z)/half, 0, 1)：接触越靠下越值钱。
        # 默认 False ⇒ 历史口径逐位不变。
        self.grip_side_deep = bool(self.base_reward_cfg.get("grip_side_deep", False))
        # grip_side_dot：侧向判定阈值 |n_z|/|n| < dot，默认 GRIP_SIDE_DOT = 0.6。
        # 调小（如 0.2）只承认"真正水平"的侧向接触，把"压方块上棱"（法线带 +0.4~+0.6 z 分量）排除在外。
        self.grip_side_dot = float(self.base_reward_cfg.get("grip_side_dot", self.GRIP_SIDE_DOT))
        # 课程"先夹持、后抬升"（doc/batch_plan.md §19）：lift/airborne 的正奖励乘以 grip 门，
        # 门 = clip(r_grip_raw / lift_grip_full, 0, 1)。grip 低时抬升不给分；负的 lift 罚不打折，
        # 否则"压顶不抬"反而因免罚变便宜。默认 False ⇒ gate 恒 1.0，x*1.0 位相同。
        self.lift_grip_gate = bool(self.base_reward_cfg.get("lift_grip_gate", False))
        self.lift_grip_full = float(self.base_reward_cfg.get("lift_grip_full", 0.6))
        # 记忆门（doc/batch_plan.md §19.6）：抬腕第一步会瞬间抹掉侧向接触，若门只看当步 grip，
        # 抬升正奖励在动作开始的同一帧就消失，策略学不到"先卸掌面、再抬腕"。
        # 打开后用本回合出现过的最大 grip 当门（单调），一旦夹持达标，剩余步数都按满门算；
        # 方块高度项仍要求真的把方块抬起来，所以"只记门、不抬"拿不到分。
        self.lift_grip_latch = bool(self.base_reward_cfg.get("lift_grip_latch", False))
        self._gate_mem = 0.0
        self.reward_names = list(type(self).reward_names)
        # step_coeff 不写死：改 max_episode_steps 时若系数不变，单回合总奖励会随步数线性漂移。
        # 参考实现按 500/(max_episode_steps*frame_skip) 归一，使任意回合长度下的分数可比。
        self.max_episode_steps = int(self.cfg.get("max_episode_steps", 250))
        self.reward_clip = float(self.base_reward_cfg.get("clip", 20.0))
        # 参考实现：每个系数都是长度 = 阶段数的数组，按当前阶段取列
        n_stage = max(1, len(self.stage_defs))
        self._n_stages = n_stage
        self.rcoeff = {}
        for _k, _dflt in self.COEFF_DEFAULTS.items():
            _v = self.base_reward_cfg.get(_k, _dflt)
            _arr = np.atleast_1d(np.asarray(_v, dtype=np.float64)).ravel()
            if _arr.size == 1:
                _arr = np.full(n_stage, float(_arr[0]))
            elif _arr.size != n_stage:
                raise ValueError("[cube_grasp] %s 长度 %d != 阶段数 %d（stages 数）"
                                 % (_k, _arr.size, n_stage))
            self.rcoeff[_k] = _arr
        self._stage_idx = 0
        if "stage" in self.base_reward_cfg:
            _st = list(self.base_reward_cfg["stage"])
            if len(_st) != n_stage:
                raise ValueError("[cube_grasp] reward.stage 长度 %d != stages 数 %d"
                                 % (len(_st), n_stage))

        self.action_scale = float(self.act_cfg.get("scale", 0.05))
        # 手臂 6 维与手 20 维可以给不同的增量尺度：手关节行程 1.5-2.2 rad，
        # 用统一的 0.05 rad/步时闭合需要 30+ 步，实测会先把方块推走（见 train.md §7）。
        self.hand_scale = float(self.act_cfg.get("hand_scale", self.action_scale))
        # 手部"绝对目标"模式：见 doc/batch_plan.md §8。增量式动作下，握持需要策略每步
        # 持续输出 |a|≈2-4 的闭合量（EMA 把目标拉回实测 q），示范握持态不是平衡点；
        # 改成以复位预抓姿态为参考的绝对目标后，a=0 就是"保持预抓"，闭合可以由一个
        # 常值动作维持。
        self.hand_abs = bool(self.act_cfg.get("hand_abs", False))
        self.hand_abs_scale = float(self.act_cfg.get("hand_abs_scale", 0.7))
        self.hand_ref = None
        # 手臂绝对目标模式（handad2 批次）：增量式下 a=0 时目标跟着实测 q 走，手臂靠 PD
        # 没有回正力，会缓慢下沉，方块因此从指间滑出；改成"参考姿态 + 尺度·a"后 a=0 即保持。
        self.arm_abs = bool(self.act_cfg.get("arm_abs", False))
        self.arm_abs_scale = float(self.act_cfg.get("arm_abs_scale", 0.10))
        self.arm_ref = None
        self.ema_alpha = float(self.act_cfg.get("ema_alpha", 0.5))
        # 控制步长：不要写死 timestep*10，改 frame_skip 时速度量纲必须跟着变
        self.frame_skip = int(self.act_cfg.get("frame_skip", 10))

        # 物体几何：box/ellipsoid/capsule（语义见 scripts/build_model.py 的 OBJECTS）。
        # 历史 cube 只走 box 分支，数值与改动前一致。
        self.cube_geom_type = str(self.cube_cfg.get("geom_type", "box"))
        self.cube_half = float(self.cube_cfg.get("half", 0.03))
        _sz = self.cube_cfg.get("size", None)
        if self.cube_geom_type == "capsule":
            # 语义 size=[半长 L, 半径 r]；MuJoCo geom_size=(r, L)，任务几何按躺姿局部 x 轴。
            _L, _r = (float(_sz[0]), float(_sz[1])) if _sz is not None else (self.cube_half, self.cube_half)
            self.cube_half3 = np.array([_L, _r, _r], dtype=np.float64)
        elif _sz is not None:
            self.cube_half3 = np.asarray(_sz, dtype=np.float64).ravel()[:3].copy()
        else:
            self.cube_half3 = np.full(3, self.cube_half, dtype=np.float64)
        self.cube_body_name = str(self.cube_cfg.get("body", "cube"))
        self.cube_joint_name = str(self.cube_cfg.get("joint", "cube_free"))
        self.cube_size0 = self.cube_half3.copy()
        self.cube_x_range = list(self.cube_cfg.get("x_range", [0.53, 0.57]))
        self.cube_y_range = list(self.cube_cfg.get("y_range", [-0.02, 0.02]))
        self.cube_z = float(self.cube_cfg.get("z", 0.03))
        self.cube_yaw_noise = float(self.cube_cfg.get("yaw_noise", 0.1))

        # ---- 域随机化（robust1，用户 m03911）：不写这些键时 full 值 = base 值，行为与历史逐位一致 ----
        # rand_scale 由课程档位（stages[].rand_scale）控制：0=名义分布，1=full；reset 采样时线性插值。
        # 观测维度 122 不变（要 resume 36M ckpt，且 m03098 禁额外观测）⇒ 尺寸/质量属部分可观测。
        self.cube_half0 = self.cube_half
        self.cube_z0 = self.cube_z
        self.cube_size_delta = float(self.cube_cfg.get("size_delta", 0.0))
        self.cube_x_range_full = list(self.cube_cfg.get("x_range_full", self.cube_x_range))
        self.cube_y_range_full = list(self.cube_cfg.get("y_range_full", self.cube_y_range))
        self.cube_yaw_full = float(self.cube_cfg.get("yaw_noise_full", self.cube_yaw_noise))
        _msf = self.cube_cfg.get("mass_scale_full", None)
        self.cube_mass_full = None if _msf is None else [float(_msf[0]), float(_msf[1])]
        self._rand_scale = 1.0
        if self.stage_defs:
            self._rand_scale = float(self.stage_defs[0].get("rand_scale", 1.0))

        self.goal_quat = np.array(self.goal_cfg.get("quat", [0.4930, -0.5069, -0.5068, 0.4931]), dtype=np.float64)
        self.goal_quat /= np.linalg.norm(self.goal_quat)
        # goal_quat_yaw_free：只约束"手掌朝向（z 轴倾斜）"，放开绕世界 z 的 yaw。
        # 动机见 doc/batch_plan.md §15：目标 quat 把腕的完整姿态钉死，策略无法转成"手指分列方块两侧"。
        self.goal_quat_yaw_free = bool(self.goal_cfg.get("yaw_free", False))
        # goal_quat_free：完全去掉姿态罚，让腕自由选择俯仰/滚转（手部安装仍为 v1）。
        # 依据 .tmp/probe_orn.py：v1 模型下相对 home 绕 y±90°/z±90° 的腕姿态 6D IK 残差 0.0000，
        # 即不换手部安装也能把四指转到朝下/朝侧。见 doc/batch_plan.md §16。
        self.goal_quat_free = bool(self.goal_cfg.get("quat_free", False))

        self.home_pose = np.zeros(len(self.joint_names), dtype=np.float64)  # bind 后填充

        # 手部预抓姿态课程（候选 1）与起始关节偏移在 bind() 里按实际关节表建立
        self._flex_idx = np.zeros(0, dtype=np.int32)
        self.hand_pregrasp = float(self.reset_cfg.get("hand_pregrasp", 0.0))
        self.home_joint_offsets = np.zeros(0, dtype=np.float64)

        # 状态
        self.last_action = np.zeros(len(self.joint_names), dtype=np.float64)
        self._ema = None
        self._ctrl_start = None
        self._ctrl_goal = None
        self._fail_penalty = 0.0
        self._logged_once = False
        self._prev_tip_mean = None
        self._cube_start_xy = None
        self._max_h = 0.0
        self._ever_lift = False
        self._ep_contact_max = 0.0
        self._grasp_stable = False
        self.reward_terms = {}
        self.one_time = {}

    # ---------------------------------------------------------------- 绑定
    def bind(self, model, data):
        super().bind(model, data)
        m = self.model

        self.cube_body = m.body(self.cube_body_name).id
        self._cube_mass0 = float(m.body_mass[self.cube_body])
        self._mass_scale = 1.0
        self.cube_jnt = m.joint(self.cube_joint_name)
        self.cube_qadr = int(self.cube_jnt.qposadr[0])
        self.cube_vadr = int(self.cube_jnt.dofadr[0])
        self.cube_geoms = np.array([g for g in range(m.ngeom) if m.geom_bodyid[g] == self.cube_body and m.geom_contype[g] != 0],
                                   dtype=np.int32)
        if self.cube_geoms.size == 0:
            self.cube_geoms = np.array([g for g in range(m.ngeom) if m.geom_bodyid[g] == self.cube_body], dtype=np.int32)

        # 接触检测：body -> (finger, part)
        self.finger_names = ["thumb", "index", "middle", "ring", "pinky"]
        self._contact_map = -np.ones((m.nbody, 2), dtype=np.int32)
        for fi, fname in enumerate(self.finger_names):
            for pi, bname in enumerate(self.robot_cfg["bodies"]["fingers"][fname]):
                self._contact_map[m.body(bname).id] = (fi, pi)
        self.tip_body_ids = np.array([m.body(b).id for b in
                                      [self.robot_cfg["bodies"]["fingers"][f][0] for f in self.finger_names]], dtype=np.int32)
        self.distal_body_ids = np.array([m.body(b).id for b in
                                         [self.robot_cfg["bodies"]["fingers"][f][1] for f in self.finger_names]], dtype=np.int32)
        self.middle_body_ids = np.array([m.body(b).id for b in
                                         [self.robot_cfg["bodies"]["fingers"][f][2] for f in self.finger_names]], dtype=np.int32)

        self.hand_pen_ids = np.array([self.joint_index(n) for n in self.robot_cfg.get("hand_penalty_joints", [])],
                                     dtype=np.int32)

        home = self.robot_cfg.get("home_pose", {})
        self.home_pose = np.array([float(home.get(n, 0.0)) for n in self.joint_names], dtype=np.float64)
        self.register_pose("home", home)

        # 手部预抓姿态课程（候选 1）：reset 时把屈曲类手关节预置到半闭合姿态。
        # 只认 flex/pip/dip/ip/mcp 这几类（15 个），abd 不动，避免手指张开度被改变。
        self._flex_idx = np.array(
            [i for i, n in enumerate(self.joint_names)
             if ("flex" in n) or n.endswith("_pip") or n.endswith("_dip")
             or n.endswith("_ip") or n.endswith("_mcp")],
            dtype=np.int32)
        _off = self.reset_cfg.get("home_joint_offsets", [0.0] * len(self.joint_names))
        _off = np.asarray(_off, dtype=np.float64).ravel()
        if _off.size == 6:
            # 允许只写 6 个手臂关节（手保持不动），其余补零
            _off = np.concatenate([_off, np.zeros(len(self.joint_names) - 6)])
        if _off.size != len(self.joint_names):
            raise ValueError("[cube_grasp] reset.home_joint_offsets 长度 %d != 关节数 %d（可写 6 或 %d）"
                             % (_off.size, len(self.joint_names), len(self.joint_names)))
        self.home_joint_offsets = _off

        self.contact_tip = np.zeros(5, dtype=np.float64)
        self.contact_distal = np.zeros(5, dtype=np.float64)
        self.contact_mid = np.zeros(5, dtype=np.float64)
        self.contact_any = np.zeros(5, dtype=np.float64)
        self.pen_tip = np.zeros(5, dtype=np.float64)
        self.pen_distal = np.zeros(5, dtype=np.float64)
        self.pen_mid = np.zeros(5, dtype=np.float64)
        # r_grip 用：contact_normal = 每指最深接触的方块外法线（诊断用）；
        # side_normal/side_pen = 每指最深"侧向"接触（|n_z|/|n| < 0.6）的法线与穿透深度。
        # 侧向单独缓存：否则"同指压顶 + 擦到侧面"时更深的顶面接触会把侧向接触吞掉。
        self.contact_normal = np.zeros((5, 3), dtype=np.float64)
        self.side_normal = np.zeros((5, 3), dtype=np.float64)
        self.side_pen = np.zeros(5, dtype=np.float64)
        # side_z：该指所选"侧向"接触点相对方块中心的高度（m），供 grip_side_deep 加权用。
        self.side_z = np.zeros(5, dtype=np.float64)
        self.penetration = 0.0

        self._reset_state()

    # ---------------------------------------------------------------- 维度
    @property
    def obs_dim(self):
        return OBS_DIM

    @property
    def act_dim(self):
        return len(self.joint_names)

    # ---------------------------------------------------------------- 状态刷新
    def _note_contact(self, fi, pi, pen_i, n, depth, side_depth, zrel=None):
        """记账单个"手指-方块"接触（拆成方法便于单测：同指的多面接触互不吞掉）。

        实测 middle 指会同时压顶（dist=-0.0133）和擦侧（dist=-0.0107）：只留"最深"会把
        侧向接触吞掉，r_grip 随即在 0/满分之间跳变，所以侧向单独缓存。
        """
        if pen_i >= depth[fi]:
            depth[fi] = pen_i
            self.contact_normal[fi] = n
        if abs(float(n[2])) < self.grip_side_dot and pen_i >= side_depth[fi]:
            side_depth[fi] = pen_i
            self.side_normal[fi] = n
            self.side_pen[fi] = pen_i
            if zrel is not None:
                self.side_z[fi] = float(zrel)
        if pi == 0:
            self.contact_tip[fi] = 1.0
            self.pen_tip[fi] = max(self.pen_tip[fi], pen_i)
        elif pi == 1:
            self.contact_distal[fi] = 1.0
            self.pen_distal[fi] = max(self.pen_distal[fi], pen_i)
        else:
            self.contact_mid[fi] = 1.0
            self.pen_mid[fi] = max(self.pen_mid[fi], pen_i)

    def _refresh_contacts(self):
        d = self.data
        self.contact_tip[:] = 0.0
        self.contact_distal[:] = 0.0
        self.contact_mid[:] = 0.0
        self.pen_tip[:] = 0.0
        self.pen_distal[:] = 0.0
        self.pen_mid[:] = 0.0
        self.contact_normal[:] = 0.0
        self.side_normal[:] = 0.0
        self.side_pen[:] = 0.0
        self.side_z[:] = 0.0
        pen = 0.0
        depth = np.full(5, -1.0)
        side_depth = np.full(5, -1.0)
        cube_geoms = self.cube_geoms
        for i in range(d.ncon):
            con = d.contact[i]
            g1, g2 = con.geom1, con.geom2
            if g1 in cube_geoms:
                other = g2
            elif g2 in cube_geoms:
                other = g1
            else:
                continue
            bid = self.model.geom_bodyid[other]
            fi, pi = self._contact_map[bid]
            if fi < 0:
                continue
            if con.dist < pen:
                pen = con.dist
            pen_i = max(0.0, -float(con.dist))
            # 方块的外法线（frame 由 geom1 指向 geom2）
            n = con.frame[:3] if g1 in cube_geoms else -con.frame[:3]
            zrel = float(con.pos[2]) - float(self.cube_pos()[2])
            self._note_contact(fi, pi, pen_i, n, depth, side_depth, zrel)
        # 与参考实现 env.py 的 contact_state 一致：指尖传感器帧 | 远节，不含中节
        self.contact_any = np.maximum(self.contact_tip, self.contact_distal)
        self.penetration = max(0.0, -pen)

    def wrist_vel(self):
        """腕部 body 的世界系线速度 (3,) —— 与参考 measure.get_wrist_vel 同一口径。"""
        res = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_XBODY,
                                 int(self._body_ids["wrist"][0]), res, 0)
        return res[3:].copy()

    # ---------------------------------------------------------------- 几何量
    def cube_pos(self):
        return self.data.xpos[self.cube_body].copy()

    def cube_quat(self):
        return self.data.xquat[self.cube_body].copy()

    def cube_vel(self):
        v = self.data.qvel[self.cube_vadr:self.cube_vadr + 6].copy()
        return v[:3], v[3:]

    def cube_min_corner_z(self):
        """物体最低点离地高度（box/ellipsoid/capsule 各自的支撑函数）。"""
        R = quat_to_mat(self.cube_quat())
        t = self.cube_geom_type
        if t == "ellipsoid":
            sup = float(np.sqrt(np.sum((self.cube_half3 * R[2, :]) ** 2)))
        elif t == "capsule":
            # 躺姿胶囊：轴 = 局部 x，线段 ±L 沿 x，再加半径 r 的球支撑。
            sup = float(abs(R[2, 0]) * self.cube_half3[0] + self.cube_half3[1])
        else:
            h = self.cube_half3
            if bool(np.all(h == h[0])):
                # 立方体沿用旧标量式，保证与改动前逐位一致（float 加法顺序不同会差 1e-18）
                sup = float(self.cube_half * (abs(R[2, 0]) + abs(R[2, 1]) + abs(R[2, 2])))
            else:
                sup = float(h[0] * abs(R[2, 0]) + h[1] * abs(R[2, 1]) + h[2] * abs(R[2, 2]))
        return float(self.cube_pos()[2] - sup)

    def tip_positions(self):
        return self.site_positions_matrix("fingertips")

    def tip_dist_to_cube_surface(self):
        """每个指尖到物体表面的距离（物体内部为 0；非 box 为解析/近似距离）。"""
        tips = self.tip_positions()
        c = self.cube_pos()
        R = quat_to_mat(self.cube_quat())
        local = (tips - c) @ R  # world -> cube local (R^T v == v @ R)
        t = self.cube_geom_type
        if t == "ellipsoid":
            h = np.maximum(self.cube_half3, 1e-9)
            s = np.sqrt(np.sum((local / h) ** 2, axis=1))
            radial = np.linalg.norm(local, axis=1)
            return np.maximum(radial * (1.0 - 1.0 / np.maximum(s, 1e-9)), 0.0)
        if t == "capsule":
            L, r = float(self.cube_half3[0]), float(self.cube_half3[1])
            seg = local.copy()
            seg[:, 0] = np.clip(seg[:, 0], -L, L)
            seg[:, 1:] = 0.0
            return np.maximum(np.linalg.norm(local - seg, axis=1) - r, 0.0)
        over = np.maximum(np.abs(local) - self.cube_half3, 0.0)
        return np.linalg.norm(over, axis=1)

    # ---------------------------------------------------------------- 动作 -> ctrl
    def compute_ctrl(self, action):
        action = np.asarray(action, dtype=np.float64)
        q = self.joint_pos()
        scale = np.full(self.act_dim, self.action_scale)
        scale[6:] = self.hand_scale
        target = q + scale * action
        if self.arm_abs:
            if self.arm_ref is None:
                raise RuntimeError("[cube_grasp] arm_abs 需要先 reset() 建立 arm_ref，"
                                   "否则会静默退化成增量式")
            target[:6] = self.arm_ref + self.arm_abs_scale * action[:6]
        if self.hand_abs:
            if self.hand_ref is None:
                raise RuntimeError("[cube_grasp] hand_abs 需要先 reset() 建立 hand_ref，"
                                   "否则会静默退化成增量式")
            target[6:] = self.hand_ref + self.hand_abs_scale * action[6:]
        target = np.clip(target, self.cmd_lows, self.cmd_highs)
        if self._ema is None:
            self._ema = target.copy()
        else:
            self._ema = self.ema_alpha * target + (1.0 - self.ema_alpha) * self._ema
        self._ema = np.clip(self._ema, self.cmd_lows, self.cmd_highs)
        # 参考实现 env.py: start_pos = current_pos（实测关节角），每步把指令锚回实际位置；
        # 取上一条 ctrl 会让目标跑在实际位置前面、跟踪误差累积成抖动。
        self._ctrl_start = q.copy()
        self._ctrl_goal = self._ema.copy()
        return self._ctrl_goal

    @property
    def ctrl_goal(self):
        """最近一次 compute_ctrl 得到的 EMA 目标（供测试/调试读取）。"""
        return self._ctrl_goal

    def ctrl_at(self, k, n):
        """frame_skip 内第 k 步（1..n）的线性插值指令。"""
        a = float(k) / float(n)
        return self._ctrl_start + (self._ctrl_goal - self._ctrl_start) * a

    # ---------------------------------------------------------------- 观测
    def get_observation(self):
        q = self.joint_pos()
        qd = self.joint_vel()
        tips = self.tip_positions().ravel()
        cube_p = self.cube_pos()
        cube_q = self.cube_quat()
        cube_l, cube_w = self.cube_vel()
        cube_q_pos = cube_q if cube_q[0] >= 0.0 else -cube_q
        wrist_p, wrist_q = self.body_pose("wrist")

        obs = np.empty(OBS_DIM, dtype=np.float64)
        obs[0:26] = q
        obs[26:52] = qd
        obs[52:67] = tips
        obs[67:70] = cube_p
        obs[70:74] = cube_q
        obs[74:77] = cube_l
        obs[77:80] = cube_w
        obs[80:84] = cube_q_pos
        obs[84:110] = self.last_action
        obs[110:115] = self.contact_any
        obs[115:118] = wrist_p
        obs[118:122] = wrist_q
        return obs

    # ---------------------------------------------------------------- 奖励
    # 参考实现 envs/reward.py：每项系数是长度 = 阶段数的数组，_c() 取当前阶段那一列。
    def _c(self, key):
        arr = self.rcoeff[key]
        return float(arr[min(self._stage_idx, arr.size - 1)])

    def _lift_gate(self, r_grip_raw):
        """课程门：grip 原始分达到 lift_grip_full 才放行抬升/离地正奖励（默认关闭恒 1.0）。

        lift_grip_latch 打开时把门换成"本回合见过的最大 grip"，避免抬腕卸掉侧向接触的瞬间
        就把抬升奖励一起掐掉。
        """
        if not self.lift_grip_gate:
            return 1.0
        v = float(r_grip_raw)
        if self.lift_grip_latch:
            if v > self._gate_mem:
                self._gate_mem = v
            v = self._gate_mem
        return float(np.clip(v / max(self.lift_grip_full, 1e-9), 0.0, 1.0))

    @property
    def step_coeff(self):
        """单步奖励归一系数：500/(max_episode_steps*frame_skip)。"""
        n = max(1, int(getattr(self, "max_episode_steps", 250)))
        return 500.0 / (n * max(1, self.frame_skip))

    @property
    def step_dt(self):
        """控制步长（model 在 bind 之后才可用，故做成属性）。"""
        return float(self.model.opt.timestep) * self.frame_skip

    def goal_height_term(self, wrist_z, wrist_vz):
        """腕高项（已乘系数），三项相加后做 tanh 软钳位，全式 C∞、梯度处处连续。

        1) 高度正奖励  up * tanh(slope*(z - mid))
           z < mid 为负、z > mid 为正，单调递增；d/dz 峰值 = up*slope（1/m），两端平滑饱和。
        2) 下落速度惩罚  down * softplus_min(0, vz)
           softplus 平滑后的 min(0, vz)：vz>=0 时≈0（不奖励也不惩罚上升），vz<0 越掉越罚；
           平滑宽度 soft 保证 vz=0 附近导数连续。
        3) 低腕惩罚  -down * dead * g_low,  g_low = 0.5*(1+tanh(k*(z_low-z))) ∈ (0,1)
           用 tanh 代替参考实现的 clip(50*(z_low-z),-1,1)，去掉 z=z_low / z=z_low±0.02 的两处折点。
        4) 软钳位 bound*tanh(x/bound) 代替硬 clip：|x|<<bound 时近似线性（斜率 1），
           大信号平滑饱和，不在边界处产生梯度跳变。
        """
        up = self._c("r_goal_height_up")
        mid = self._c("r_goal_height_mid")
        slope = max(1e-6, self._c("r_goal_height_slope"))
        kk = max(1e-6, self._c("r_goal_height_gate_k"))
        z_low = self._c("r_goal_height_zlow")
        soft = max(1e-4, self._c("r_goal_height_soft"))
        bound = max(1e-3, self._c("r_goal_height_clip"))
        down = self._c("r_goal_height")
        dead = self._c("r_goal_height_dead")

        p_up = float(np.tanh(slope * (wrist_z - mid)))
        # softplus 版 min(0,vz)：-soft*log(1+exp(-vz/soft))，数值稳定写法用 logaddexp
        v_neg = -soft * float(np.logaddexp(0.0, -wrist_vz / soft))
        g_low = 0.5 * (1.0 + float(np.tanh(kk * (z_low - wrist_z))))
        raw = up * p_up + down * (v_neg - dead * g_low)
        return bound * float(np.tanh(raw / bound))

    def lift_term(self, chr_, r_contact):
        """r_lift 的纯函数形式（便于逐项单测）。

        chr_ < 0 是"没抬起来"的基线罚（贴地时 -0.01）；符号始终等于 chr_ 的符号，
        门 r_lift_gate（默认 2.0 = 历史口径；gate15 实验 1.5）只缩放幅度、不改符号：
        sigmoid 让门附近梯度连续，不做硬分支。
        """
        gate = self._c("r_lift_gate")
        arg = self._c("r_contact_slope") * chr_ * (r_contact - gate)
        return float(np.clip(25.0 * sigmoid(arg) * chr_, -1.0, 1.0))

    @staticmethod
    def _quat_rot(q, v):
        """把向量 v 用四元数 q（w,x,y,z）旋转到世界系。"""
        q = np.asarray(q, dtype=np.float64)
        q = q / max(np.linalg.norm(q), 1e-12)
        w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        return R @ np.asarray(v, dtype=np.float64)

    GRIP_SIDE_DOT = 0.6      # |n_z|/|n| < 0.6 视为侧向接触
    # 平滑权重口径：穿透 0.5 mm 拿满权重。实测静止接触穿透 1e-5~1e-4 m（自重压地板 0.1 mm、
    # 手指搭上去 0.03 mm），真挤压 ≥0.2 mm；硬门在门槛处是阶跃、没有"再压深一点更值"的梯度，
    # 所以改成 w = clip(pen/0.5mm, 0, 1) 的连续权重。
    GRIP_PEN_FULL = 5e-4
    GRIP_COV = 0.15          # 每个侧向接触指（封顶 2 指）的覆盖率分

    # ---- 手形塑形（shape1）：指尖贴方块侧面 + 四周分布 + 接近人手姿态 ----
    SHAPE_Z_BAND = 0.012      # 目标高度带：方块中线 ±1.2 cm
    SHAPE_SIGMA = 0.012       # 指尖到"侧面中带"的距离尺度（1.2 cm 内仍有梯度）
    SHAPE_NEAR = 0.005        # 距侧面 <= 5 mm 视为"近贴"，才计入覆盖面
    SHAPE_CONTACT_FULL = 2.0  # 侧面接触指数到 2 指时门满（见评审 B1 的接触门控）
    SHAPE_W_TIP = 0.6         # 五指平均贴合分权重
    SHAPE_W_COVER = 0.5       # 侧面覆盖（1~4 面）权重
    SHAPE_W_POSE = 0.3        # 人手姿态先验权重
    SHAPE_POSE_SIGMA = 0.45   # 关节角先验的尺度（rad）
    # 人手示范（archive/demo_bc/data/bc_pipe50h.npz 中 cube z>0.08 的 918 帧）手关节均值，
    # 顺序同 joint_pos()[6:]：thumb cmc_flex/abd, mcp, ip；index/middle/ring/pinky 各 mcp_flex/abd, pip, dip。
    SHAPE_POSE_MEAN = np.array([
        0.62, -1.10, 1.32, 0.80,
        1.49, -0.35, 1.90, 0.74,
        1.43, -0.18, 1.63, 0.78,
        1.30, 0.00, 1.69, 0.77,
        1.50, 0.53, 0.99, 0.68,
    ])

    def grip_term(self, normals, pens=None, zs=None):
        """侧向接触 + 对向接触的"夹持分"（纯函数，便于逐项单测）。

        normals: (5,3) 每指最深"侧向"接触的方块外法线（task.side_normal）；全零行 = 该指没有侧向接触。
        pens:    (5,)  对应穿透深度（task.side_pen）；None = 权重全 1（单测用）。
        侧向判定自洽地由法线推出（|n_z|/|n| < 0.6），不依赖调用方另传标志。
        返回 0~1.3：0.15·min(Σw, 2) + 1.0·max(w_i·w_j·对向度)，w = clip(pen/0.5mm, 0, 1)。
        量级（step_coeff 0.2、contact_coeff 0.5）：两指搭同面 w=1 -> 0.30 raw = 0.06/步，
        合计（含 contact 0.128/步）= 0.188/步，略低于三指压顶的 0.190/步，避免"搭侧面不闭合"
        变成更划算的停滞点；对向度=1 才给满 1.0（合计 0.26/步以上）。
        "压顶"（法线 +z）不算侧向，压顶再多也是 0 分；
        两根手指分别顶住相对的两个侧面时对向度 = 1，这是能抬起方块的最小条件。
        """
        normals = np.asarray(normals, dtype=np.float64)
        if pens is None:
            w = np.ones(5, dtype=np.float64)
        else:
            w = np.clip(np.asarray(pens, dtype=np.float64) / self.GRIP_PEN_FULL, 0.0, 1.0)
        if zs is not None:
            # 接触点越高越不值钱：rel_z = +half（顶棱）-> 0，rel_z = 0（中线）-> 1，更下饱和在 1。
            half = float(self.cube_half)
            w = w * np.clip((half - np.asarray(zs, dtype=np.float64)) / max(half, 1e-9), 0.0, 1.0)
        n_side = 0.0
        ups = []
        ws = []
        for i in range(5):
            if w[i] <= 0.0:
                continue
            n = normals[i]
            mn = float(np.linalg.norm(n))
            if mn < 1e-9 or abs(float(n[2])) / mn >= self.grip_side_dot:
                continue
            n_side += float(w[i])
            ups.append(n[:2] / float(np.linalg.norm(n[:2]) + 1e-12))
            ws.append(float(w[i]))
        opp = 0.0
        for i in range(len(ups)):
            for j in range(i + 1, len(ups)):
                d = float(np.clip(-float(np.dot(ups[i], ups[j])), 0.0, 1.0))
                opp = max(opp, ws[i] * ws[j] * d)
        return self.GRIP_COV * min(float(n_side), 2.0) + 1.0 * opp

    def shape_term(self, tips, cube_p, cube_R, q_hand, side_mask):
        """手形塑形分（纯函数，便于单测）。返回 (tip_score, cover, pose, gate, raw)。

        tips: (5,3) 世界系指尖位置；cube_p/cube_R: 方块中心与旋转；
        q_hand: (20,) 手关节角（joint_pos()[6:]）；
        side_mask: (5,) bool，每个手指本步是否有"侧向接触"（真接触，不是距离）。
        1) tip_score：每个指尖到"方块侧面中带"（|rel_z|<=1.2cm 的四个侧面）的距离 d，
           分 = exp(-(d/1.2cm)^2)；五指平均。非接触指尖也计分，这是"把手指带到侧面"的梯度。
        2) cover：只数**真正有侧向接触**（side_mask）且 d <= 5mm 的指尖覆盖了几个不同侧面，
           (n-1)/3。评审 B1：若数所有近贴指尖，2 指轻碰 + 其余 3 指停在 4.9mm 外即可 cover=1。
        3) pose：与示范帧手关节均值的平均高斯相似度（sigma=0.45 rad）；
           乘 tip_score 后再进 raw（评审 B2）：否则指尖在方块中心/顶面上空、只要摆出示范姿态就能白拿 0.3。
        4) gate：侧向接触数（0~5）线性升到 1（0/0.5/1 于 0/1/2 指）。
           若不用接触门控，指尖在侧面外 14mm 张开悬停就能白拿 cover；也不能用"近贴 3 指"硬门
           （实测几乎恒 0、没梯度）。
        raw = gate*(0.6*tip + 0.5*cover + 0.3*pose*tip)，0~1.4。
        """
        rel = ((np.asarray(tips, dtype=np.float64) - np.asarray(cube_p, dtype=np.float64))
               @ np.asarray(cube_R, dtype=np.float64))
        hx, hy = float(self.cube_half3[0]), float(self.cube_half3[1])
        mask = np.asarray(side_mask, dtype=bool).reshape(-1)
        if mask.size != 5:
            raise ValueError("[cube_grasp] shape_term 需要 5 个 side_mask，收到 %d" % mask.size)
        dx = np.maximum(np.abs(rel[:, 0]) - hx, 0.0)
        dy = np.maximum(np.abs(rel[:, 1]) - hy, 0.0)
        dz = np.maximum(np.abs(rel[:, 2]) - self.SHAPE_Z_BAND, 0.0)
        dist = np.sqrt(dx * dx + dy * dy + dz * dz)
        # 指尖在方块水平投影内（穿进方块）时，用"到最近侧面的距离"，不能算 0 距离满分。
        dx_in = np.maximum(hx - np.abs(rel[:, 0]), 0.0)
        dy_in = np.maximum(hy - np.abs(rel[:, 1]), 0.0)
        inside = (dx_in > 0.0) & (dy_in > 0.0)
        d_in = np.minimum(dx_in, dy_in)
        dist = np.where(inside, np.sqrt(d_in * d_in + dz * dz), dist)
        s = np.exp(-(dist / self.SHAPE_SIGMA) ** 2)
        tip_score = float(np.mean(s))
        face = np.where(
            np.abs(rel[:, 0]) >= np.abs(rel[:, 1]),
            np.where(rel[:, 0] >= 0.0, 0, 1),
            np.where(rel[:, 1] >= 0.0, 2, 3),
        )
        near = (dist <= self.SHAPE_NEAR) & mask
        n_faces = int(len(np.unique(face[near]))) if bool(np.any(near)) else 0
        cover = float(np.clip((n_faces - 1) / 3.0, 0.0, 1.0))
        q = np.asarray(q_hand, dtype=np.float64)
        pose = float(np.mean(np.exp(-0.5 * ((q - self.SHAPE_POSE_MEAN) / self.SHAPE_POSE_SIGMA) ** 2)))
        n_contact = int(mask.sum())
        gate = float(np.clip(float(n_contact) / self.SHAPE_CONTACT_FULL, 0.0, 1.0))
        raw = gate * (self.SHAPE_W_TIP * tip_score + self.SHAPE_W_COVER * cover
                      + self.SHAPE_W_POSE * pose * tip_score)
        return tip_score, cover, pose, gate, float(raw)

    def compute_reward(self, action, prev_action, done=False, truncated=False):
        d = self.data
        if not (np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel))):
            return 0.0, {"error": "model NAN"}

        action = np.asarray(action, dtype=np.float64)
        cube_p = self.cube_pos()
        wrist_p, wrist_q = self.body_pose("wrist")
        half = self.cube_half
        h_rel = max(0.0, float(cube_p[2]) - half)   # 参考量：方块中心相对"落地面"的抬升
        h_min = self.cube_min_corner_z()            # 最低角点离地高度（airborne 用）
        # 示范起始态：_lift_ref 是方块"开局时"的最低角高度。所有抬升/腾空/超时结算
        # 都减去它——否则从空中开局、什么都不做就能白拿 airborne 与 lift 分，
        # 最优解会变成"把方块按在 10cm 别动"，而 ever_lift 永远不动（reviewer B1）。
        ref = float(getattr(self, "_lift_ref", 0.0))
        h_eff = max(0.0, h_rel - ref)
        h_min_eff = max(0.0, h_min - ref)
        terms = {}

        # ---- r_goal：xy + z + quat + height --------------------------
        goal_xy = cube_p[:2].copy()
        goal_xy[0] -= 0.08                          # 参考：目标点在方块中心后方 8cm
        xy_err = float(np.linalg.norm(wrist_p[:2] - goal_xy))
        xy_dead = float(np.clip(xy_err - self._c("r_goal_dead"), 0.0, 100.0))
        r_goal_xy = -float(np.clip(xy_dead / 0.05, 0.0, 1.0))

        if self.goal_quat_free:
            # 完全放开腕部姿态：只保留位置项，姿态由策略自行选择（手部安装不变，仍是 v1）。
            ang = 0.0
        elif self.goal_quat_yaw_free:
            # 只比"手掌轴相对竖直方向的倾角"，方位角（绕世界 z 的 yaw）完全不罚。
            z_axis = self._quat_rot(wrist_q, np.array([0.0, 0.0, 1.0]))
            z_goal = self._quat_rot(self.goal_quat, np.array([0.0, 0.0, 1.0]))
            tilt_w = float(np.arccos(np.clip(abs(z_axis[2]) / max(float(np.linalg.norm(z_axis)), 1e-12), 0.0, 1.0)))
            tilt_g = float(np.arccos(np.clip(abs(z_goal[2]) / max(float(np.linalg.norm(z_goal)), 1e-12), 0.0, 1.0)))
            ang = abs(tilt_w - tilt_g)
        else:
            q_dot = float(np.clip(abs(np.dot(wrist_q, self.goal_quat)), 0.0, 1.0))
            ang = 2.0 * float(np.arccos(q_dot))
        r_goal_quat = -float(np.clip(ang / np.pi, 0.0, 1.0))

        # z 项量的是"腕部相对方块的高度"：z_err=0 时腕在方块中心，负值=压下去
        z_err = float(wrist_p[2] - cube_p[2])
        r_goal_z = (float(np.tanh(80.0 * (z_err - half - 0.03)))
                    - float(np.tanh(80.0 * (z_err - (0.05 + half) - 0.04))) - 0.88)

        # 腕部高度项：高度越高越好（正奖励）+ 下落速度惩罚 + 低腕惩罚，全部平滑（C∞）
        # 腕速用 MuJoCo 世界系 body 线速度（对应参考 measure.get_wrist_vel），
        # 不用相邻控制步差分：差分把仿真噪声放大 1/step_dt(=50) 倍，奖励每步都在抖。
        wrist_vz = float(self.wrist_vel()[2])
        r_goal_height = self.goal_height_term(float(wrist_p[2]), wrist_vz)
        terms["goal"] = self._c("r_goal_coeff") * (r_goal_xy + r_goal_z + r_goal_quat + r_goal_height)

        # ---- r_reach ------------------------------------------------
        dists = self.tip_dist_to_cube_surface()
        d_eff = float(np.mean(dists))
        r_reach = -(1.0 - np.exp(-d_eff * d_eff / 0.06))
        terms["reach"] = self._c("r_reach_coeff") * r_reach

        # ---- r_contact ----------------------------------------------
        if self.contact_side_only:
            # 只把"侧向"接触算作抓取接触：压顶（法线接近 ±z）不计。
            # 侧向缓存 side_normal/side_pen 由 _refresh_contacts 按 |n_z|/|n| < GRIP_SIDE_DOT 维护，
            # 已把"同指压顶 + 擦侧"分开记账（见 _note_contact），所以这里数指头是可靠的。
            side_hit = (np.linalg.norm(self.side_normal, axis=1) > 1e-9).astype(np.float64)
            n_tip = float(side_hit.sum())
            n_mid = 0.0
            all_pen = float(self.side_pen.sum())
        else:
            tip_hit = np.maximum(self.contact_tip, self.contact_distal)
            n_tip = float(tip_hit.sum())
            n_mid = float(self.contact_mid.sum())
            all_pen = float(self.pen_tip.sum() + self.pen_distal.sum() + 0.5 * self.pen_mid.sum())
        strength = float(np.clip(all_pen / 0.005, 0.0, 1.0))
        r_contact = float(np.clip(0.6 * n_tip + 0.25 * n_mid + 0.1 * strength, 0.0, 3.0))
        terms["contact"] = self._c("r_contact_coeff") * r_contact

        # ---- r_grip：侧向 + 对向接触（"夹住"区别于"压顶"） ----------
        # coeff==0 且未开课程门时短路：默认口径逐位不变（仍写入 +0.0），不付 grip_term 开销
        c_grip = self._c("r_grip_coeff")
        need_grip = (c_grip != 0.0) or self.lift_grip_gate
        r_grip_raw = 0.0 if not need_grip else self.grip_term(
            self.side_normal, self.side_pen, self.side_z if self.grip_side_deep else None)
        terms["grip"] = c_grip * r_grip_raw
        # ---- r_shape：手形塑形（指尖贴侧面 + 四周覆盖 + 人手姿态） -------
        c_shape = self._c("r_shape_coeff")
        if c_shape != 0.0:
            terms["shape"] = c_shape * self.shape_term(
                self.tip_positions(), cube_p, quat_to_mat(self.cube_quat()), self.joint_pos()[6:],
                np.linalg.norm(self.side_normal, axis=1) > 1e-9)[4]
        else:
            terms["shape"] = 0.0

        # 课程门：0 = 没有夹持（抬升不给正分），1 = 夹持达标（满额）。
        gate = self._lift_gate(r_grip_raw)
        self._ep_contact_max = max(self._ep_contact_max, r_contact)

        # ---- r_lift -------------------------------------------------
        chr_ = h_eff - 0.01
        r_lift = self.lift_term(chr_, r_contact)
        terms["lift"] = self._c("r_lift_coeff") * (r_lift * gate if r_lift > 0.0 else r_lift)

        # ---- r_airborne ---------------------------------------------
        r_air = float(np.clip(20.0 * h_min_eff, 0.0, 2.0))
        terms["airborne"] = self._c("r_airborne_coeff") * r_air * gate

        # ---- r_move -------------------------------------------------
        qd = self.joint_vel()
        tau = d.actuator_force[self.act_ids]
        power = float(np.sum(qd * qd) + np.sum(np.abs(tau * qd)) + np.sum(action * action))
        r_move = float(np.clip(-0.0015 * power, -1.0, 0.0))
        terms["move"] = self._c("r_move_coeff") * r_move

        # ---- r_cube_move --------------------------------------------
        v_lin, v_ang = self.cube_vel()
        kk = float(np.clip(3.0 - r_contact, 1.0, 2.0))
        r_cube = -(kk * (max(0.0, float(np.linalg.norm(v_lin[:2])) - 0.35)
                         + 0.1 * max(0.0, float(np.linalg.norm(v_ang)) - 8.0)))
        terms["cube_move"] = self._c("r_cube_coeff") * r_cube

        # ---- r_hand_pos ---------------------------------------------
        qh = self.joint_pos()
        neg_sum = 0.0
        for idx in self.hand_pen_ids:
            a_j = float(qh[idx])
            a_neg = min(0.0, a_j - float(self.home_pose[idx]))
            if a_j < -0.3:
                neg_sum += -(a_neg + 0.3)
        r_hand = -float(np.clip(1.5 * neg_sum / max(1, len(self.hand_pen_ids)), 0.0, 1.0))
        terms["hand_pos"] = self._c("r_hand_coeff") * r_hand

        # 稠密项：×step_coeff 后 clip（"每步"量纲一致，改回合长度不改变分数尺度）
        reward = float(np.clip(float(sum(terms.values())) * self.step_coeff,
                               -self.reward_clip, self.reward_clip))

        # 一次性事件（失败罚 / 超时结算）：不乘 step_coeff、不进 clip
        self.one_time = {}
        obj_move = float(np.linalg.norm(cube_p[:2] - self._cube_start_xy))
        self._last_fail = None
        if obj_move > self._c("r_cube_ofr_distance") or float(cube_p[2]) < half - 0.01:
            p = float(self.term_cfg.get("fail_penalty", -10.0)) * self._c("r_cube_ofr_coeff")
            reward += p
            self.one_time["fail"] = p
            self._last_fail = "cube_moved" if obj_move > self._c("r_cube_ofr_distance") else "cube_dropped"
            self._reset_cube_in_place()

        if truncated:
            s = self._c("r_special_height")
            b = 100.0 * self._c("r_maxHight_coeff") * (
                s * self._ep_max_h_rel + (1.0 - s) * h_eff)
            reward += b
            self.one_time["timeout"] = b

        self._max_h = max(self._max_h, h_min_eff)
        self._ep_max_h_rel = max(self._ep_max_h_rel, h_eff)
        if h_min_eff > self.term_cfg.get("lift_eps", 0.01):
            self._ever_lift = True
        self.reward_terms = terms
        return reward, terms

    # ---------------------------------------------------------------- 终止
    def check_termination(self):
        done, info = super().check_termination()
        if done:
            return True, info
        if not (np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel))):
            return True, {"failure": "model_nan"}
        return False, {}

    def _reset_cube_in_place(self):
        """方块被推走/掉落后就地重随机（回合继续；对应参考实现的 env.respawn_cube）。

        重刷后同步更新出生点、峰值与接触缓存，避免旧的 _cube_start_xy 让下一步又判失败。
        """
        m, d = self.model, self.data
        cx, cy, yaw = self._sample_cube_pose()
        d.qpos[self.cube_qadr:self.cube_qadr + 3] = (cx, cy, self._cube_z_now())
        d.qpos[self.cube_qadr + 3:self.cube_qadr + 7] = (np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2))
        d.qvel[self.cube_vadr:self.cube_vadr + 6] = 0.0
        self._cube_start_xy = np.array([cx, cy], dtype=np.float64)
        self._ever_lift = False
        self._ep_max_h_rel = 0.0
        mujoco.mj_forward(m, d)
        self._refresh_contacts()
        # 重刷后方块回到地面：抬升基线也要归零，否则示范开局触发"推走"重刷后，
        # 本回合剩下的抬升全都记不进来（reviewer B2 实测 3cm 抬升记 0）。
        self._lift_ref = max(0.0, float(self.cube_min_corner_z()))

    # ---------------------------------------------------------------- 重置
    def _reset_state(self):
        self._max_h = 0.0
        self._ep_max_h_rel = 0.0
        self._ever_lift = False
        # 抬升基线：正常回合为 0；示范起始态回合是"方块已经在空中"的高度，
        # 抬升指标只算策略在此基础上的新增抬升，避免白拿分。
        self._lift_ref = 0.0
        # 起始态分桶：True=从桌面/地面起步（策略必须自己完成抓取），
        # False=示范帧开局（可能手里已经握着方块）。判据只看 _g 桶。
        self._demo_ground = True
        self._ep_contact_max = 0.0
        self._prev_tip_mean = None
        self._last_fail = None
        self._grasp_stable = False
        self._ema = None
        self.reward_terms = {}

    def reset(self):
        # 记忆门按回合清零：上一回合的夹持不能给新回合的抬升放行。
        self._gate_mem = 0.0
        m, d = self.model, self.data
        if getattr(self, "_pending_mass", None) is not None:
            # 质量课程：mj_setConst 会把 qpos 复位，只能在 reset 开头、随机化之前应用
            self.set_cube_mass_scale(self._pending_mass)
            self._pending_mass = None
        # 域随机化：尺寸/质量在这里采样并写入 model（mj_setConst 会复位 qpos，必须在写 qpos 之前）
        self._resample_cube_params()
        self._reset_state()

        qpos = self.home_pose + self.home_joint_offsets
        if self.hand_pregrasp != 0.0:
            # 半闭合起点：指尖向掌心收 0.15 rad 左右，策略从“快夹住”附近出发
            qpos[self._flex_idx] += self.hand_pregrasp
        noise = float(self.reset_cfg.get("joint_noise", 0.02))
        if noise > 0.0:
            # 参考实现：26 个关节（含 20 个手关节）都加 ±noise 均匀噪声
            qpos += self.rng.uniform(-noise, noise, qpos.shape[0])
        qpos = np.clip(qpos, self.joint_lows, self.joint_highs)

        d.qpos[:] = m.qpos0
        d.qpos[self.qpos_adr] = qpos

        cx, cy, yaw = self._sample_cube_pose()
        d.qpos[self.cube_qadr:self.cube_qadr + 3] = (cx, cy, self._cube_z_now())
        d.qpos[self.cube_qadr + 3:self.cube_qadr + 7] = (np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2))
        d.qvel[:] = 0.0

        self._cube_start_xy = np.array([cx, cy], dtype=np.float64)
        self.data.ctrl[self.act_ids] = np.clip(qpos, self.ctrl_lows, self.ctrl_highs)
        self._ema = np.clip(qpos, self.cmd_lows, self.cmd_highs)
        # 绝对目标模式的参考姿态 = 复位时的预抓姿态（含 hand_pregrasp 偏移，也含 joint_noise
        # —— reset 之后 q[6:] 与之逐位相等，所以 t=0 不会额外跳变；见 doc/batch_plan.md §8.2）
        self.hand_ref = np.clip(qpos[6:], self.cmd_lows[6:], self.cmd_highs[6:]).copy()
        self.arm_ref = np.clip(qpos[:6], self.cmd_lows[:6], self.cmd_highs[:6]).copy()
        self.last_action = np.zeros(self.act_dim, dtype=np.float64)

        mujoco.mj_forward(m, d)
        # 起始净空保护：改预抓姿态/方块范围后可能又贴住方块（无保护时 200 次 reset 有 2 次
        # 约 2.8 mm 的初始穿透）。关节 2 角度减小 = 手腕抬高（home 2.33→2.26 即为此），
        # 这里按 1 mm 阈值逐步减小 joint2（每次 -0.015 rad ≈ 指尖抬高 0.6 cm）。
        for _ in range(4):
            if self._initial_penetration() > -1e-3:
                break
            qpos = qpos.copy()
            qpos[1] = max(qpos[1] - 0.015, self.joint_lows[1])
            d.qpos[self.qpos_adr] = qpos
            d.ctrl[self.act_ids] = np.clip(qpos, self.ctrl_lows, self.ctrl_highs)
            self._ema = np.clip(qpos, self.cmd_lows, self.cmd_highs)
            mujoco.mj_forward(m, d)

        settle = int(self.reset_cfg.get("settle_steps", 0))
        for _ in range(settle):
            mujoco.mj_step(m, d)
        if self.hand_abs and settle > 0:
            # settle 会改变实测姿态；参考姿态必须跟着走，否则 a=0 的目标不是当前姿态
            self.hand_ref = np.clip(self.joint_pos()[6:], self.cmd_lows[6:],
                                    self.cmd_highs[6:]).copy()
        if self.arm_abs and settle > 0:
            self.arm_ref = np.clip(self.joint_pos()[:6], self.cmd_lows[:6],
                                   self.cmd_highs[:6]).copy()

        self._refresh_contacts()
        self._prev_tip_mean = self.tip_positions().mean(axis=0)

        prob = float(self.reset_cfg.get("demo_init_prob", 0.0))
        if self._demo is not None and prob > 0.0 and self.rng.random() < prob:
            i = int(self.rng.randint(0, len(self._demo["qpos"])))
            d.qpos[:] = self._demo["qpos"][i]
            d.qvel[:] = self._demo["qvel"][i]
            self._ema = self._demo["ema"][i].astype(np.float64).copy()
            self.last_action = self._demo["lasta"][i].astype(np.float64).copy()
            d.ctrl[self.act_ids] = np.clip(self._ema, self.ctrl_lows, self.ctrl_highs)
            mujoco.mj_forward(m, d)
            self._refresh_contacts()
            # 指标必须只记"策略自己做到的"：示范帧里方块可能已在空中，
            # 若把它记成 ever_lift/max_h，判据就失去意义。
            self._ever_lift = False
            self._lift_ref = max(0.0, float(self.cube_min_corner_z()))
            self._demo_ground = bool(self._lift_ref < 0.01)
            self._cube_start_xy = d.qpos[
                self.cube_qadr:self.cube_qadr + 2].astype(np.float64).copy()
            self._prev_tip_mean = self.tip_positions().mean(axis=0)
            if self.hand_abs:
                # 绝对目标模式：参考姿态必须跟着示范帧走，否则 a=0 会把手指拉回预抓
                # （评审实测：331/500 帧 demo 手姿态与预抓差 >0.7 rad，首步指尖移动 11 cm）
                self.hand_ref = np.clip(self._ema[6:], self.cmd_lows[6:],
                                        self.cmd_highs[6:]).copy()
            if self.arm_abs:
                # 同理：a=0 必须保持示范帧的臂位，否则腕会掉、方块从指间滑出
                self.arm_ref = np.clip(self._ema[:6], self.cmd_lows[:6],
                                       self.cmd_highs[:6]).copy()

        return self.get_observation()

    def _initial_penetration(self):
        """手/臂几何与方块的初始穿透深度（负值 = 穿透，返回最深的那个；无接触返回 0）。"""
        worst = 0.0
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in self.cube_geoms or g2 in self.cube_geoms:
                other = g2 if g1 in self.cube_geoms else g1
                # 世界体（地面）不算：地面接触 dist 恒 ≈0，不代表手-方块穿透
                if self.model.geom_bodyid[other] != 0 and float(c.dist) < worst:
                    worst = float(c.dist)
        return worst

    # ---------------------------------------------------------------- 域随机化（robust1）
    def _rand_lerp(self, a, b, r):
        """按 rand_scale 从 base 值线性插到 full 值（r=0 时与历史逐位相同）。"""
        return float(a) + float(r) * (float(b) - float(a))

    def _sample_cube_pose(self):
        """采样方块出生 xy 与 yaw（随机化幅度按当前档的 rand_scale 插值）。"""
        r = float(self._rand_scale)
        xlo = self._rand_lerp(self.cube_x_range[0], self.cube_x_range_full[0], r)
        xhi = self._rand_lerp(self.cube_x_range[1], self.cube_x_range_full[1], r)
        ylo = self._rand_lerp(self.cube_y_range[0], self.cube_y_range_full[0], r)
        yhi = self._rand_lerp(self.cube_y_range[1], self.cube_y_range_full[1], r)
        yaw_max = self._rand_lerp(self.cube_yaw_noise, self.cube_yaw_full, r)
        cx = self.rng.uniform(xlo, xhi)
        cy = self.rng.uniform(ylo, yhi)
        yaw = self.rng.uniform(-yaw_max, yaw_max)
        return cx, cy, yaw

    def _cube_z_now(self):
        """方块中心的出生高度：名义值 + 半边长变化，保证随机尺寸后方块底面仍贴地。"""
        return self.cube_z0 + (self.cube_half - self.cube_half0)

    def _resample_cube_params(self):
        """按 rand_scale 采样本回合方块尺寸/质量并写入 model；未配置时什么都不做（不额外消耗随机数）。"""
        r = float(self._rand_scale)
        delta = self.cube_size_delta * r
        half = self.cube_half0
        if delta > 0.0:
            half = self.cube_half0 + self.rng.uniform(-delta, delta)
        mass_scale = float(getattr(self, "_mass_scale", 1.0))
        if self.cube_mass_full is not None and r > 0.0:
            lo = 1.0 + r * (self.cube_mass_full[0] - 1.0)
            hi = 1.0 + r * (self.cube_mass_full[1] - 1.0)
            mass_scale *= self.rng.uniform(lo, hi)
        self._apply_cube_params(half, mass_scale)

    def _apply_cube_params(self, half, mass_scale):
        """写 geom_size / body_mass / body_inertia 并 mj_setConst 更新派生量（invweight0/rbound）。

        必须在写 qpos 之前调用（reset 已保证）。实心立方体（边长 2h）惯量 I = (2/3)·m·h²。
        依据 .tmp/probe_resize.py：运行时改 geom_size 后 MuJoCo 不会自动更新质量/惯量，
        手动写回再 mj_setConst 可让方块稳定落在 z = half 的高度。
        """
        m = self.model
        half = float(half)
        k = half / max(float(self.cube_half0), 1e-9)
        if self.cube_geom_type == "box" and np.all(self.cube_size0 == self.cube_size0[0]):
            # 正立方体：直接用采样半边长，避免 size0*(half/half0) 的 1 ulp 误差破坏历史逐位一致
            size = np.full(3, half, dtype=np.float64)
        else:
            size = self.cube_size0 * k
        mass = self._cube_mass0 * float(mass_scale)
        t = self.cube_geom_type
        if t == "ellipsoid":
            inertia = (mass / 5.0) * np.array([size[1] ** 2 + size[2] ** 2,
                                               size[0] ** 2 + size[2] ** 2,
                                               size[0] ** 2 + size[1] ** 2])
            n_axis = 3
        elif t == "capsule":
            L, r = float(size[0]), float(size[1])
            inertia = mass * np.array([0.5 * r * r,
                                       (3.0 * r * r + 4.0 * L * L) / 12.0,
                                       (3.0 * r * r + 4.0 * L * L) / 12.0])
            n_axis = 2
        else:
            hx, hy, hz = float(size[0]), float(size[1]), float(size[2])
            if abs(hx - hy) < 1e-12 and abs(hy - hz) < 1e-12:
                # 立方体分支：保持历史表达式，数值与改动前逐位一致。
                inertia = np.full(3, (2.0 / 3.0) * mass * hx * hx)
            else:
                inertia = (mass / 3.0) * np.array([hy * hy + hz * hz,
                                                   hx * hx + hz * hz,
                                                   hx * hx + hy * hy])
            n_axis = 3
        g0 = int(self.cube_geoms[0])
        target = size[:n_axis]
        if t == "capsule":
            # 任务侧尺寸是 [半长 L, 半径 r]；MuJoCo geom_size 是 (半径, 半长)。
            target = np.array([size[1], size[0]], dtype=np.float64)
        changed = any(abs(float(m.geom_size[g0, i]) - float(target[i])) > 1e-12 for i in range(n_axis))
        changed = changed or abs(float(m.body_mass[self.cube_body]) - mass) > 1e-12
        if changed:
            for g in self.cube_geoms:
                m.geom_size[int(g), :n_axis] = target
            m.body_mass[self.cube_body] = mass
            m.body_inertia[self.cube_body, :] = inertia
            mujoco.mj_setConst(m, self.data)
        self.cube_half = half
        self.cube_half3 = size

    def set_cube_mass_scale(self, scale):
        """课程用：设置方块质量倍率（阶段档），改完必须重算惯量与派生量。"""
        scale = float(scale)
        changed = abs(scale - float(getattr(self, "_mass_scale", 1.0))) > 1e-9
        self._mass_scale = scale
        if changed:
            # 尺寸可能已被上一回合随机化，沿用当前半边长重新计算惯量
            self._apply_cube_params(self.cube_half, scale)

    # ---------------------------------------------------------------- 课程
    def _on_stage_change(self, stage):
        stage = int(stage)
        self._stage_idx = max(0, min(stage - 1, self._n_stages - 1))
        sc = 1.0
        if 0 < stage <= len(self.stage_defs):
            sc = float(self.stage_defs[stage - 1].get("mass_scale", 1.0))
            dip = self.stage_defs[stage - 1].get("demo_init_prob")
            if dip is not None:
                self.reset_cfg["demo_init_prob"] = float(dip)
        self._pending_mass = sc   # 下一回合 reset 时生效（mj_setConst 会复位 qpos）
        # 域随机化档位（robust1）：0=名义分布，1=full；缺省 1.0（未配 full 键时无影响）
        self._rand_scale = 1.0
        if 0 < stage <= len(self.stage_defs):
            self._rand_scale = float(self.stage_defs[stage - 1].get("rand_scale", 1.0))

    # ---------------------------------------------------------------- 指标
    def get_metrics(self):
        return {
            "cube_h": self.cube_min_corner_z(),
            "max_h": self._max_h,
            "max_h_rel": self._ep_max_h_rel,
            "ever_lift": float(self._ever_lift),
            "hold_h": self.cube_min_corner_z(),
            "contact_max": self._ep_contact_max,
            "demo_ground": float(self._demo_ground),
            "n_tip_contact": float(self.contact_any.sum()),
            "grasp_stable": float(self._grasp_stable),
            # 判据护栏用：最大穿透深度（5 指尖里最深，正数）
            "pen_max": float(np.max(self.pen_tip + self.pen_mid + self.pen_distal)),
        }
