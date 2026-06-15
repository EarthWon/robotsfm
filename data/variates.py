# %%
from dataclasses import dataclass
from typing import Optional
import numpy as np

@dataclass
class Variate:
    """
    단일 채널 시계열 하나를 표현하는 작은 데이터 클래스, 컨테이너.
    hz 직접 지정 또는 timestamps로 자동 추정.
    """
    data      : np.ndarray
    channel   : str
    hz        : Optional[int]        = None
    timestamps: Optional[np.ndarray] = None
    valid_mask: Optional[np.ndarray] = None

    @property
    def effective_hz(self):
        """ hz 반환 """
        if self.hz:
            return self.hz
        return int(round(1 / np.median(np.diff(self.timestamps))))

    @property
    def duration(self):
        """ 데이터 길이 또는 timestamps로 계산된 실제 duration(seconds). """
        if self.timestamps is not None:
            return float(self.timestamps[-1] - self.timestamps[0])
        return len(self.data) / self.hz

    def slice_by_time(self, t0, t1):
        """
        timestamps 기준으로 t0~t1 구간만 잘라낸 새 Variate 객체.
        timestamps 없으면 hz로 계산.
        """
        if self.timestamps is not None:
            mask = (self.timestamps >= t0) & (self.timestamps <= t1)
            valid_mask = self.valid_mask[mask] if self.valid_mask is not None else None
            return Variate(self.data[mask],
                           self.channel,
                           self.hz,
                           self.timestamps[mask] - t0, #0초부터 시작하도록 보정
                           valid_mask
                           )
        s, e = int(t0 * self.hz), int(t1 * self.hz)
        valid_mask = self.valid_mask[s:e] if self.valid_mask is not None else None
        return Variate(self.data[s:e], self.channel, self.hz, valid_mask=valid_mask)


# %%
