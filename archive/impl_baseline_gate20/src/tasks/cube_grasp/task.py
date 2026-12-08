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
    # 描述.txt 的 8 项。max_height / cube_ofr 是参考实现里的可选附加项（configs/ref_run4.yaml 用），
    # 只有 reward 里显式给出对应键时才计算并计入 reward_names。
    reward_names = ["goal", "reach", "contact", "lift", "airborne", "move", "cube_move", "hand_pos"]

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

        self.base_reward_cfg = dict(cfg.get("reward", {}))
        self.reward_cfg = dict(self.base_reward_cfg)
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
        self.ema_alpha = float(self.act_cfg.get("ema_alpha", 0.5))
        # 控制步长：不要写死 timestep*10，改 frame_skip 时速度量纲必须跟着变
        self.frame_skip = int(self.act_cfg.get("frame_skip", 10))

        self.cube_half = float(self.cube_cfg.get("half", 0.03))
        self.cube_x_range = list(self.cube_cfg.get("x_range", [0.53, 0.57]))
        self.cube_y_range = list(self.cube_cfg.get("y_range", [-0.02, 0.02]))
        self.cube_z = float(self.cube_cfg.get("z", 0.03))
        self.cube_yaw_noise = float(self.cube_cfg.get("yaw_noise", 0.1))

        self.goal_quat = np.array(self.goal_cfg.get("quat", [0.4930, -0.5069, -0.5068, 0.4931]), dtype=np.float64)
        self.goal_quat /= np.linalg.norm(self.goal_quat)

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

        self.cube_body = m.body("cube").id
        self._cube_mass0 = float(m.body_mass[self.cube_body])
        self._mass_scale = 1.0
        self.cube_jnt = m.joint("cube_free")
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
    def _refresh_contacts(self):
        d = self.data
        self.contact_tip[:] = 0.0
        self.contact_distal[:] = 0.0
        self.contact_mid[:] = 0.0
        self.pen_tip[:] = 0.0
        self.pen_distal[:] = 0.0
        self.pen_mid[:] = 0.0
        pen = 0.0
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
            if pi == 0:
                self.contact_tip[fi] = 1.0
                self.pen_tip[fi] = max(self.pen_tip[fi], pen_i)
            elif pi == 1:
                self.contact_distal[fi] = 1.0
                self.pen_distal[fi] = max(self.pen_distal[fi], pen_i)
            else:
                self.contact_mid[fi] = 1.0
                self.pen_mid[fi] = max(self.pen_mid[fi], pen_i)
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
        R = quat_to_mat(self.cube_quat())
        return float(self.cube_pos()[2] - self.cube_half * (abs(R[2, 0]) + abs(R[2, 1]) + abs(R[2, 2])))

    def tip_positions(self):
        return self.site_positions_matrix("fingertips")

    def tip_dist_to_cube_surface(self):
        """每个指尖到方块表面的距离（盒内为 0）。"""
        tips = self.tip_positions()
        c = self.cube_pos()
        R = quat_to_mat(self.cube_quat())
        local = (tips - c) @ R  # world -> cube local (R^T v == v @ R)
        over = np.maximum(np.abs(local) - self.cube_half, 0.0)
        return np.linalg.norm(over, axis=1)

    # ---------------------------------------------------------------- 动作 -> ctrl
    def compute_ctrl(self, action):
        action = np.asarray(action, dtype=np.float64)
        q = self.joint_pos()
        scale = np.full(self.act_dim, self.action_scale)
        scale[6:] = self.hand_scale
        target = q + scale * action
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
        terms = {}

        # ---- r_goal：xy + z + quat + height --------------------------
        goal_xy = cube_p[:2].copy()
        goal_xy[0] -= 0.08                          # 参考：目标点在方块中心后方 8cm
        xy_err = float(np.linalg.norm(wrist_p[:2] - goal_xy))
        xy_dead = float(np.clip(xy_err - self._c("r_goal_dead"), 0.0, 100.0))
        r_goal_xy = -float(np.clip(xy_dead / 0.05, 0.0, 1.0))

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
        tip_hit = np.maximum(self.contact_tip, self.contact_distal)
        n_tip = float(tip_hit.sum())
        n_mid = float(self.contact_mid.sum())
        all_pen = float(self.pen_tip.sum() + self.pen_distal.sum() + 0.5 * self.pen_mid.sum())
        strength = float(np.clip(all_pen / 0.005, 0.0, 1.0))
        r_contact = float(np.clip(0.6 * n_tip + 0.25 * n_mid + 0.1 * strength, 0.0, 3.0))
        terms["contact"] = self._c("r_contact_coeff") * r_contact
        self._ep_contact_max = max(self._ep_contact_max, r_contact)

        # ---- r_lift -------------------------------------------------
        chr_ = h_rel - 0.01
        rc_arg = self._c("r_contact_slope") * chr_ * (r_contact - 2.0)
        r_lift = float(np.clip(25.0 * sigmoid(rc_arg) * chr_, -1.0, 1.0))
        terms["lift"] = self._c("r_lift_coeff") * r_lift

        # ---- r_airborne ---------------------------------------------
        r_air = float(np.clip(20.0 * h_min, 0.0, 2.0))
        terms["airborne"] = self._c("r_airborne_coeff") * r_air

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
                s * self._ep_max_h_rel + (1.0 - s) * h_rel)
            reward += b
            self.one_time["timeout"] = b

        self._max_h = max(self._max_h, h_min)
        self._ep_max_h_rel = max(self._ep_max_h_rel, h_rel)
        if h_min > self.term_cfg.get("lift_eps", 0.01):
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
        cx = self.rng.uniform(*self.cube_x_range)
        cy = self.rng.uniform(*self.cube_y_range)
        yaw = self.rng.uniform(-self.cube_yaw_noise, self.cube_yaw_noise)
        d.qpos[self.cube_qadr:self.cube_qadr + 3] = (cx, cy, self.cube_z)
        d.qpos[self.cube_qadr + 3:self.cube_qadr + 7] = (np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2))
        d.qvel[self.cube_vadr:self.cube_vadr + 6] = 0.0
        self._cube_start_xy = np.array([cx, cy], dtype=np.float64)
        self._ever_lift = False
        self._ep_max_h_rel = 0.0
        mujoco.mj_forward(m, d)
        self._refresh_contacts()

    # ---------------------------------------------------------------- 重置
    def _reset_state(self):
        self._max_h = 0.0
        self._ep_max_h_rel = 0.0
        self._ever_lift = False
        self._ep_contact_max = 0.0
        self._prev_tip_mean = None
        self._last_fail = None
        self._grasp_stable = False
        self._ema = None
        self.reward_terms = {}

    def reset(self):
        m, d = self.model, self.data
        if getattr(self, "_pending_mass", None) is not None:
            # 质量课程：mj_setConst 会把 qpos 复位，只能在 reset 开头、随机化之前应用
            self.set_cube_mass_scale(self._pending_mass)
            self._pending_mass = None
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

        cx = self.rng.uniform(*self.cube_x_range)
        cy = self.rng.uniform(*self.cube_y_range)
        yaw = self.rng.uniform(-self.cube_yaw_noise, self.cube_yaw_noise)
        d.qpos[self.cube_qadr:self.cube_qadr + 3] = (cx, cy, self.cube_z)
        d.qpos[self.cube_qadr + 3:self.cube_qadr + 7] = (np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2))
        d.qvel[:] = 0.0

        self._cube_start_xy = np.array([cx, cy], dtype=np.float64)
        self.data.ctrl[self.act_ids] = np.clip(qpos, self.ctrl_lows, self.ctrl_highs)
        self._ema = np.clip(qpos, self.cmd_lows, self.cmd_highs)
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

        self._refresh_contacts()
        self._prev_tip_mean = self.tip_positions().mean(axis=0)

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

    def set_cube_mass_scale(self, scale):
        """课程用：按比例缩放方块质量（0.2/0.5/1.0），改完必须 mj_setConst 重算惯量。"""
        scale = float(scale)
        if abs(scale - float(getattr(self, "_mass_scale", 1.0))) < 1e-9:
            return
        self._mass_scale = scale
        self.model.body_mass[self.cube_body] = self._cube_mass0 * scale
        mujoco.mj_setConst(self.model, self.data)

    # ---------------------------------------------------------------- 课程
    def _on_stage_change(self, stage):
        stage = int(stage)
        self._stage_idx = max(0, min(stage - 1, self._n_stages - 1))
        sc = 1.0
        if 0 < stage <= len(self.stage_defs):
            sc = float(self.stage_defs[stage - 1].get("mass_scale", 1.0))
        self._pending_mass = sc   # 下一回合 reset 时生效（mj_setConst 会复位 qpos）

    # ---------------------------------------------------------------- 指标
    def get_metrics(self):
        return {
            "cube_h": self.cube_min_corner_z(),
            "max_h": self._max_h,
            "max_h_rel": self._ep_max_h_rel,
            "ever_lift": float(self._ever_lift),
            "hold_h": self.cube_min_corner_z(),
            "contact_max": self._ep_contact_max,
            "n_tip_contact": float(self.contact_any.sum()),
            "grasp_stable": float(self._grasp_stable),
        }
