"""H3用マクロ発表カレンダー.

FOMC: 連邦準備制度の公式カレンダー (federalreserve.gov/monetarypolicy/fomccalendars.htm)
から取得した政策決定日 (会合2日目)。2020年は定例会合のみ (緊急会合 3/3, 3/15 は
「事前にポジション調整できるカレンダー」ではないため含めない)。
NFP (雇用統計): 原則として毎月第1金曜というBLSの慣例から生成した近似。
連邦祝日等でずれる月があるため、厳密な検証ではBLSアーカイブで要確認 (既知の限界)。
CPI: BLSのアーカイブ取得が困難なため v1 では未収録 (FOMCが最大の分散イベント)。
"""
import pandas as pd

FOMC_DATES = [
    # 2020 (定例)
    "2020-01-29", "2020-04-29", "2020-06-10", "2020-07-29", "2020-09-16", "2020-11-05", "2020-12-16",
    # 2021
    "2021-01-27", "2021-03-17", "2021-04-28", "2021-06-16", "2021-07-28", "2021-09-22", "2021-11-03", "2021-12-15",
    # 2022
    "2022-01-26", "2022-03-16", "2022-05-04", "2022-06-15", "2022-07-27", "2022-09-21", "2022-11-02", "2022-12-14",
    # 2023
    "2023-02-01", "2023-03-22", "2023-05-03", "2023-06-14", "2023-07-26", "2023-09-20", "2023-11-01", "2023-12-13",
    # 2024
    "2024-01-31", "2024-03-20", "2024-05-01", "2024-06-12", "2024-07-31", "2024-09-18", "2024-11-07", "2024-12-18",
    # 2025
    "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18", "2025-07-30", "2025-09-17", "2025-10-29", "2025-12-10",
    # 2026
    "2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17", "2026-07-29", "2026-09-16", "2026-10-28", "2026-12-09",
]


def fomc_dates() -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(FOMC_DATES, utc=True))


def nfp_dates(start: str = "2020-01-01", end: str = "2026-12-31") -> pd.DatetimeIndex:
    """第1金曜ルールによる近似 (BLS慣例)。"""
    out = []
    for per in pd.period_range(start, end, freq="M"):
        first = pd.Timestamp(per.start_time).tz_localize("UTC")
        offset = (4 - first.weekday()) % 7  # 金曜=4
        out.append(first + pd.Timedelta(days=offset))
    return pd.DatetimeIndex(out)


def release_dummy(index: pd.DatetimeIndex, kind: str = "fomc") -> pd.Series:
    dates = fomc_dates() if kind == "fomc" else nfp_dates()
    s = pd.Series(0.0, index=index)
    idx = index.normalize()
    hit = idx.isin(dates.normalize())
    s[hit] = 1.0
    return s
