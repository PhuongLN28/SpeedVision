"""Tinh toc do v = s / t.

Phuong phap A (chinh): xe cat vach vao (y = 0) va vach ra (y = L).
  Thoi diem cat vach duoc NOI SUY giua 2 frame lien tiep, nen sai so
  thoi gian nho hon nhieu so voi dem frame nguyen.
  v_A = L / |t_ra - t_vao|

Phuong phap B (kiem tra cheo): hoi quy tuyen tinh y(t) = v*t + b
  tren moi diem cua xe nam trong ROI. He so goc = van toc.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MS_TO_KMH = 3.6


@dataclass
class SpeedResult:
    track_id: int
    cls: int
    t_enter: float
    t_exit: float
    v_a_kmh: float
    v_b_kmh: float | None
    n_points: int


@dataclass
class TrackState:
    cls_votes: dict[int, int] = field(default_factory=dict)
    samples: list[tuple[float, float, float]] = field(default_factory=list)  # (t, x_m, y_m)
    crossings: dict[str, float] = field(default_factory=dict)              # 'near'/'far' -> t
    last_seen: float = 0.0
    result: SpeedResult | None = None
    rejected: bool = False
    reg_cache: tuple[int, float | None] | None = None                     # (so mau, v_B km/h)

    @property
    def cls(self) -> int:
        """Loại xe = class xuất hiện nhiều nhất (bus/truck hay bị nhầm qua lại).

        Input: không có
        Output: id class (int)
        """
        return max(self.cls_votes, key=self.cls_votes.get)


def interpolate_crossing(t1: float, y1: float, t2: float, y2: float, c: float) -> float | None:
    """Nội suy tuyến tính thời điểm y(t) cắt giá trị c giữa 2 mẫu.

    Input: t1, y1, t2, y2: 2 mẫu liên tiếp (giây, mét); c: giá trị vạch
    Output: thời điểm cắt (giây) hoặc None nếu không cắt
    """
    if y1 == y2 or (y1 - c) * (y2 - c) > 0:
        return None
    return t1 + (t2 - t1) * (c - y1) / (y2 - y1)


def regression_speed(ts: np.ndarray, ys: np.ndarray) -> float | None:
    """Ước lượng vận tốc |dy/dt| bằng hồi quy tuyến tính bình phương tối thiểu.

    Input: ts: thời gian (giây); ys: vị trí dọc đường (mét)
    Output: vận tốc m/s, hoặc None nếu < 2 mẫu / không đổi thời gian
    """
    if len(ts) < 2 or np.ptp(ts) <= 0:
        return None
    slope = np.polyfit(ts, ys, 1)[0]
    return abs(float(slope))


class SpeedEstimator:
    def __init__(self, length_m: float, width_m: float, min_track_points: int = 5,
                 min_kmh: float = 1.0, max_kmh: float = 200.0, forget_after_s: float = 2.0,
                 lateral_margin_m: float = 1.0):
        """Khởi tạo bộ ước lượng tốc độ cho một vùng đo.

        Input: length_m, width_m: kích thước ROI (m); min_track_points; min_kmh/max_kmh: ngưỡng lọc; forget_after_s; lateral_margin_m
        Output: None
        """
        self.L = float(length_m)
        self.W = float(width_m)
        self.min_pts = min_track_points
        self.min_kmh = min_kmh
        self.max_kmh = max_kmh
        self.forget = forget_after_s
        self.margin = lateral_margin_m
        self.tracks: dict[int, TrackState] = {}
        self.results: list[SpeedResult] = []

    # ------------------------------------------------------------------
    def _in_width(self, x: float) -> bool:
        """Kiểm tra x có nằm trong bề ngang ROI (cộng biên lề).

        Input: x: mét
        Output: bool
        """
        return -self.margin <= x <= self.W + self.margin

    def _inside(self, x: float, y: float) -> bool:
        """Kiểm tra điểm có nằm trong ROI (bề ngang + giữa 2 vạch).

        Input: x, y: mét
        Output: bool
        """
        return self._in_width(x) and 0.0 <= y <= self.L

    def update(self, t: float, ids: np.ndarray, classes: np.ndarray, xy_m: np.ndarray,
               valid: np.ndarray | None = None) -> None:
        """Cập nhật trạng thái các track trong một frame, phát hiện cắt vạch và chốt kết quả.

        Input: t: giây; ids, classes: (N,); xy_m: (N, 2) mét; valid: (N,) bool, False -> bỏ qua điểm (vd. bbox bị cắt ở mép ảnh)
        Output: None (kết quả mới thêm vào self.results)
        """
        if valid is None:
            valid = np.ones(len(ids), dtype=bool)
        for tid, c, (x, y), ok in zip(ids, classes, xy_m, valid):
            tid = int(tid)
            st = self.tracks.get(tid)
            if st is None:
                st = self.tracks[tid] = TrackState()
            st.last_seen = t
            st.cls_votes[int(c)] = st.cls_votes.get(int(c), 0) + 1
            if not ok:
                continue
            if st.samples:
                t0, x0, y0 = st.samples[-1]
                for name, c_line in (("near", 0.0), ("far", self.L)):
                    if name in st.crossings:
                        continue
                    tc = interpolate_crossing(t0, y0, t, float(y), c_line)
                    if tc is not None:
                        # diem cat vach phai nam trong be ngang cua ROI
                        xc = x0 + (x - x0) * ((tc - t0) / (t - t0) if t != t0 else 0.0)
                        if self._in_width(xc):
                            st.crossings[name] = tc
            st.samples.append((t, float(x), float(y)))
            if st.result is None and not st.rejected and len(st.crossings) == 2:
                self._finalize(tid, st)
        # xoa track da mat lau
        for tid in [k for k, s in self.tracks.items() if t - s.last_seen > self.forget]:
            del self.tracks[tid]

    def _finalize(self, tid: int, st: TrackState) -> None:
        """Chốt v_A (và v_B) khi xe đã cắt cả 2 vạch.

        Input: tid: ID track; st: TrackState đủ crossings
        Output: None (thêm SpeedResult, hoặc đánh dấu rejected nếu ngoài ngưỡng)
        """
        t_near, t_far = st.crossings["near"], st.crossings["far"]
        dt = abs(t_far - t_near)
        if dt <= 0:
            st.rejected = True
            return
        v_a = self.L / dt * MS_TO_KMH
        v_b = self._regression_kmh(st)
        if not (self.min_kmh <= v_a <= self.max_kmh):
            st.rejected = True
            return
        st.result = SpeedResult(tid, st.cls, min(t_near, t_far), max(t_near, t_far),
                                v_a, v_b, len(self._inside_samples(st)))
        self.results.append(st.result)

    def _inside_samples(self, st: TrackState) -> list[tuple[float, float, float]]:
        """Lọc các mẫu của track nằm trong ROI.

        Input: st: TrackState
        Output: list (t, x_m, y_m)
        """
        return [s for s in st.samples if self._inside(s[1], s[2])]

    def _regression_kmh(self, st: TrackState) -> float | None:
        """Tốc độ v_B (km/h) bằng hồi quy trên các mẫu trong ROI, có cache theo số mẫu.

        Input: st: TrackState
        Output: km/h, hoặc None nếu chưa đủ min_track_points
        """
        # display_speed goi moi frame; chi tinh lai khi track co them mau moi
        n = len(st.samples)
        if st.reg_cache is not None and st.reg_cache[0] == n:
            return st.reg_cache[1]
        v = None
        pts = self._inside_samples(st)
        if len(pts) >= self.min_pts:
            arr = np.array(pts)
            v = regression_speed(arr[:, 0], arr[:, 2])
            if v is not None:
                v *= MS_TO_KMH
        st.reg_cache = (n, v)
        return v

    # ------------------------------------------------------------------
    def display_speed(self, tid: int) -> tuple[float, bool] | None:
        """Tốc độ để hiển thị cho một xe: v_A nếu đã chốt, ngược lại v_B tạm tính khi xe đang trong ROI.

        Input: tid: ID track
        Output: (km/h, là_kết_quả_cuối) hoặc None nếu chưa có/bị loại
        """
        st = self.tracks.get(int(tid))
        if st is None or st.rejected:
            return None
        if st.result is not None:
            return st.result.v_a_kmh, True
        if st.samples and self._inside(st.samples[-1][1], st.samples[-1][2]):
            v = self._regression_kmh(st)
            if v is not None and self.min_kmh <= v <= self.max_kmh:
                return v, False
        return None

    def trail(self, tid: int, max_len: int = 40) -> list[tuple[float, float]]:
        """Lấy vết di chuyển gần nhất của xe trên mặt đường.

        Input: tid: ID track; max_len: số điểm tối đa
        Output: list (x_m, y_m), rỗng nếu track không tồn tại
        """
        st = self.tracks.get(int(tid))
        if st is None:
            return []
        return [(x, y) for _, x, y in st.samples[-max_len:]]
