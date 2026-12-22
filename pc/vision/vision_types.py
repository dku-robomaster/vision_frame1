"""冻结的数据结构 —— **C++ 端照抄这一份**。

这里定义的字段名、单位、坐标约定一旦定下就不再改；
Python 验证完，Jetson 上的 C++ 直接照抄结构体定义（见每个类下面的 C++ 注释）。

坐标约定（全项目统一）：
- 相机坐标系：x 向右、y 向下、z 向前（OpenCV 约定）
- 角度单位：度（°），距离单位：米（m），时间戳：毫秒（ms）
- 关键点顺序：**左上 → 左下 → 右下 → 右上**（灯条四角，逆时针）
  这与 2023 年西交利物浦数据集的标注顺序一致，也和上交视觉的 PnP 物点顺序一致。
"""

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

# 颜色枚举（与 YOLO 类别表对应）
COLOR_BLUE = 0
COLOR_RED = 1

# 类别名表（14 类：蓝/红 × 编号 1-5 + O(超出) + S(小装甲)）
CLASS_NAMES = [
    "B1", "B2", "B3", "B4", "B5", "BO", "BS",
    "R1", "R2", "R3", "R4", "R5", "RO", "RS",
]


@dataclass
class Detection:
    """一次检测结果。

    C++:
        struct Detection {
            cv::Point2f pts[4];   // 灯条四角：左上/左下/右下/右上
            int class_id;         // 0-13，见 CLASS_NAMES
            float conf;           // 0-1
            cv::Rect2f bbox;       // 检测框（可选，调试用）
        };
    """

    pts: np.ndarray                 # (4,2) float32，像素坐标
    class_id: int = -1
    conf: float = 0.0
    bbox: Optional[np.ndarray] = None  # (4,) float32 xyxy

    @property
    def center(self):
        """灯条矩形中心（像素）。"""
        return self.pts.mean(axis=0)

    @property
    def is_small(self):
        """S 结尾的类别是小装甲（BS / RS）。"""
        return 0 <= self.class_id < len(CLASS_NAMES) and CLASS_NAMES[self.class_id].endswith("S")

    @property
    def color(self):
        """COLOR_BLUE / COLOR_RED。"""
        if not (0 <= self.class_id < len(CLASS_NAMES)):
            return -1
        return COLOR_BLUE if CLASS_NAMES[self.class_id].startswith("B") else COLOR_RED

    @property
    def number(self):
        """装甲板数字 0-5；小装甲记 0。"""
        if not (0 <= self.class_id < len(CLASS_NAMES)):
            return -1
        n = CLASS_NAMES[self.class_id][1]
        return int(n) if n.isdigit() else 0


@dataclass
class Armor:
    """解算出的装甲板位姿。

    C++:
        struct Armor {
            cv::Point3f pos_cam;  // 相机坐标系 (x右 y下 z前)，米
            float yaw;            // 绕 y 轴偏航，度
            int id;               // 装甲板编号 0-5
            int color;            // 0蓝 1红
            float distance;       // 相机到板中心的距离，米
        };
    """

    pos_cam: np.ndarray = field(default_factory=lambda: np.zeros(3, np.float32))
    yaw: float = 0.0
    pid: int = 0
    color: int = -1
    distance: float = 0.0

    def valid(self):
        return bool(np.all(np.isfinite(self.pos_cam)) and self.distance > 0)


@dataclass
class TargetCmd:
    """发给云台/电控的目标指令。

    C++:
        struct TargetCmd {
            float yaw, pitch, distance;   // 角度：度；距离：米
            uint8_t shoot_flag;           // 0不打 1打
            uint64_t ts;                  // 时间戳 ms
        };
    """

    yaw: float = 0.0
    pitch: float = 0.0
    distance: float = 0.0
    shoot_flag: int = 0
    ts: int = 0

    def valid(self):
        vals = (self.yaw, self.pitch, self.distance)
        return bool(all(np.isfinite(vals)))


def detections_from_result(result, conf_min=0.0):
    """把 ultralytics 的 Results 转成 Detection 列表。

    注意关键点的顺序原样保留：左上→左下→右下→右上。
    """
    out: List[Detection] = []
    if result is None or result.boxes is None or len(result.boxes) == 0:
        return out
    kps = result.keypoints.xy if result.keypoints is not None else None
    for i in range(len(result.boxes)):
        cls = int(result.boxes.cls[i])
        conf = float(result.boxes.conf[i])
        if conf < conf_min:
            continue
        if kps is not None and len(kps) > i:
            pts = np.asarray(kps[i].cpu().numpy(), dtype=np.float32)
        else:
            pts = np.zeros((4, 2), np.float32)
        bbox = np.asarray(result.boxes.xyxy[i].cpu().numpy(), dtype=np.float32)
        out.append(Detection(pts=pts, class_id=cls, conf=conf, bbox=bbox))
    return out
