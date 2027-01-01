"""Read-only Streamlit view of the site's published combination results."""
import re
from html.parser import HTMLParser

import requests
import streamlit as st
from streamlit_autorefresh import st_autorefresh

SOURCE = "https://canada28-matrix-dual.ornatebasket2.chatgpt.site/guest"
ARCHIVE_SOURCE = SOURCE.removesuffix("/guest") + "/api/v1/predictions?view=exclusion-streaks"
GROUP = r"(?:小双|小单|大双|大单)"


class GuestPage(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paragraphs = []
        self.rows = []
        self.row = None
        self.field = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row = []
        if tag == "p" or (tag in ("th", "td") and self.row is not None):
            self.field = []

    def handle_data(self, value):
        if self.field is not None:
            self.field.append(value)

    def handle_endtag(self, tag):
        if tag in ("p", "th", "td") and self.field is not None:
            value = " ".join("".join(self.field).split())
            if tag == "p":
                self.paragraphs.append(value)
            elif self.row is not None:
                self.row.append(value)
            self.field = None
        if tag == "tr" and self.row is not None:
            if len(self.row) in (7, 8) and self.row[0].isdigit():
                self.rows.append(self.row)
            self.row = None


@st.cache_data(ttl=18, show_spinner=False)
def load_guest():
    response = requests.get(SOURCE, timeout=12)
    response.raise_for_status()
    response.encoding = "utf-8"
    page = GuestPage()
    page.feed(response.text)
    target = next((p for p in page.paragraphs if re.match(r"目标第 \d+ 期", p)), "")
    if not target or not page.rows:
        raise ValueError("开奖来源未返回可识别的公开记录")
    excluded = next((p for p in page.paragraphs if re.fullmatch(r"杀一组\s+" + GROUP, p)), "")
    selected = next((p for p in page.paragraphs if re.fullmatch(r"选两组\s+" + GROUP + "、" + GROUP, p)), "")
    columns = ["期号", "开奖时间（北京）", "三球", "和值", "实际组合", "杀一组", "选两组", "特码十码"]
    joint = next((p for p in page.paragraphs if p.startswith("杀大小＋杀组合 ")), "")
    columns.append("杀大小＋杀组合")
    special = next((p for p in page.paragraphs if re.fullmatch(r"特码十码\s+\d{2}(?:、\d{2}){9}", p)), "")
    omissions = next((p.removeprefix("和值遗漏 ") for p in page.paragraphs if p.startswith("和值遗漏 ")), "")
    return target, excluded, selected, special, omissions, joint, [dict(zip(columns, row)) for row in page.rows[:50]]


@st.cache_data(ttl=18, show_spinner=False)
def load_streak_archive():
    response = requests.get(ARCHIVE_SOURCE, timeout=8)
    response.raise_for_status()
    payload = response.json()
    windows = payload.get("windows")
    if not isinstance(windows, list) or not windows:
        raise ValueError("缺少历史连错区间")
    return payload["latest_draw_issue"], windows, payload.get("days", [])


@st.cache_data(ttl=18, show_spinner=False)
def load_afternoon_simulation():
    response = requests.get(
        SOURCE.removesuffix("/guest") + "/api/v1/predictions",
        params={"view": "afternoon-simulation"},
        timeout=8,
    )
    response.raise_for_status()
    return response.json()


def exclusion_stats(rows):
    counts = dict(wins=0, losses=0, misses=0, unknown=0, sum13=0, sum14=0, current=0, longest=0, current_misses=0, longest_misses=0)
    previous_issue = None
    streak = 0
    miss_streak = 0
    latest_is_verified = False
    marked = []
    for row in sorted(rows, key=lambda item: int(item["期号"])):
        issue = int(row["期号"])
        total = row["和值"]
        mark = row["杀一组"]
        counts["sum13"] += total == "13"
        counts["sum14"] += total == "14"
        latest_is_verified = mark.startswith(("✅", "❌")) and "补算" not in mark
        missed = latest_is_verified and mark.startswith("❌")
        counts["misses"] += missed
        if missed:
            miss_streak = miss_streak + 1 if previous_issue == issue - 1 else 1
            counts["longest_misses"] = max(counts["longest_misses"], miss_streak)
        else:
            miss_streak = 0
        if total in ("13", "14"):
            outcome = "❌ 开 " + total
        elif "补算" not in mark and mark.startswith("❌"):
            outcome = "❌ 杀错"
        elif "补算" not in mark and mark.startswith("✅"):
            outcome = "✅ 杀对"
        else:
            outcome = "—"
        if outcome.startswith("❌"):
            counts["losses"] += 1
            streak = streak + 1 if previous_issue == issue - 1 else 1
            counts["longest"] = max(counts["longest"], streak)
        else:
            streak = 0
            counts["wins" if outcome.startswith("✅") else "unknown"] += 1
        previous_issue = issue
        marked.append({**row, "杀一组输赢": outcome})
    counts["current"] = None if marked and marked[-1]["杀一组输赢"] == "—" else streak
    counts["current_misses"] = miss_streak if latest_is_verified else None
    return counts, marked[::-1]


st.set_page_config(page_title="Canada28 组合预测", layout="wide")
st.title("Canada28 组合预测")
st_autorefresh(interval=20_000, key="guest-refresh")

try:
    st.session_state["guest_data"] = load_guest()
except (requests.RequestException, ValueError):
    if "guest_data" not in st.session_state:
        st.warning("暂时读不到开奖来源，页面会自动重试。")
        st.stop()
    st.warning("同步暂时失败，以下为上次成功读取的记录。")

guest_data = st.session_state["guest_data"]
if len(guest_data) == 6:
    guest_data = (*guest_data[:-1], "", guest_data[-1])
target, excluded, selected, special, omissions, joint, rows = guest_data
st.caption(target)
st.subheader("五模型组合预测")
if joint:
    st.write(joint)
if excluded and selected:
    st.write(excluded)
    st.write(selected)
else:
    st.info("本期组合预测暂不可用。")

with st.expander("杀一组模拟器 · 每天 13:00–19:00", expanded=True):
    st.caption(
        "北京时间。每天从 3,000 元起算，三组各 100 元，13、14 各 20 元，每期 340 元。"
        "开 13、14 时对应组合只退本金。杀对继续，杀错暂停，观察到杀对后从下一期恢复。按开奖时间归档，小时之间结转余额。"
    )
    try:
        afternoon = load_afternoon_simulation()
    except (requests.RequestException, ValueError):
        st.info("模拟存档暂时不可用，页面会自动重试。")
    else:
        status = {
            "waiting": "等待 13:00 自动开始",
            "active": "模拟进行中",
            "watching": "已暂停，等待杀对后恢复",
            "stopped": "余额不足，已停止",
            "closed": "今日时段已结束",
        }[afternoon["status"]]
        st.write(f'{afternoon["day"]} · {status}')
        if not afternoon["synced"]:
            st.warning(f'开奖暂未同步，以下数据截至第 {afternoon["latest_draw_issue"]} 期。')
        if afternoon["stoppedAt"] is not None:
            st.caption(f'第 {afternoon["stoppedAt"]} 期余额不足。')
        st.write(
            f'当日净盈亏 {afternoon["net"] / 100:+,.2f} 元 · '
            f'总流水 {afternoon["flow"] / 100:,.2f} 元 · '
            f'结算余额 {afternoon["balance"] / 100:,.2f} 元'
        )
        st.dataframe([
            {
                "时段（北京）": f'{row["hour"]:02}:00–{row["hour"] + 1:02}:00',
                "已结算": row["settled"],
                "暂停观察": row.get("paused"),
                "缺预测": row["missing"],
                "流水（元）": f'{row["flow"] / 100:,.2f}',
                "净盈亏（元）": f'{row["net"] / 100:+,.2f}',
            }
            for row in afternoon["hours"]
        ], hide_index=True, use_container_width=True)

stats, marked_rows = exclusion_stats(rows)
with st.expander("杀一组历史统计", expanded=True):
    current = stats["current"] if stats["current"] is not None else "未确认"
    st.write(
        f'最近 {len(rows)} 期 · 输 {stats["losses"]} 期 · 赢 {stats["wins"]} 期 · 未核对 {stats["unknown"]} 期'
    )
    st.write(f'当前连续输 {current} · 区间最长连输 {stats["longest"]} 期')
    st.write(f'杀错 {stats["misses"]} 期 · 开 13 共 {stats["sum13"]} 期 · 开 14 共 {stats["sum14"]} 期')
    current_misses = stats["current_misses"]
    st.write(
        f'当前连错 {str(current_misses) + " 期" if current_misses is not None else "未确认"}'
        f' · 区间最长连错 {stats["longest_misses"]} 期'
    )
    st.caption("连错按开奖前存档的杀组结果计算。连输包含开 13、14 或杀错，同一期计一次。缺期或无法核对会中断统计。")

daily = []
with st.expander("历史最长连错／连输（1,000 期以上）", expanded=True):
    try:
        archive_issue, windows, daily = load_streak_archive()
    except (requests.RequestException, ValueError, KeyError):
        st.info("暂时读不到长期预测存档。")
    else:
        st.caption(f"统计截至第 {archive_issue} 期。仅核对有原始杀组预测和实际和值的记录。")
        st.dataframe([
            {
                "范围": f'近 {row["window"]:,} 期' if row["window"] else "全部可用存档",
                "可核对期数": row["checked"],
                "首末可核对期号": f'{row["first"]}–{row["last"]}' if row["checked"] else "—",
                "最长连错": f'{row["longestMiss"]} 期' if row["checked"] else "—",
                "最长连输": f'{row["longestLoss"]} 期' if row["checked"] else "—",
            }
            for row in windows
        ], hide_index=True, use_container_width=True)

if daily:
    with st.expander("每日最长连续错（北京时间）", expanded=True):
        by_day = {row["day"]: row for row in daily}
        day = st.selectbox("查看日期", list(by_day))
        day_stats = by_day[day]
        st.caption(f'{day} · 可核对 {day_stats["checked"]} 期。每个北京时间自然日单独统计。')
        details = []
        for label, key in (("只算杀错", "miss"), ("杀错或开 13、14", "loss")):
            streak = day_stats[key]
            for period in streak["periods"] or [None]:
                details.append({
                    "规则": label,
                    "最长连续错": f'{streak["longest"]} 期',
                    "开奖时段（北京）": f'{period["start"]}–{period["end"]}' if period else "—",
                    "期号": f'{period["first"]}–{period["last"]}' if period else "—",
                })
        st.dataframe(details, hide_index=True, use_container_width=True)

st.subheader("特码十码")
if special:
    st.write(special.removeprefix("特码十码 "))
else:
    st.info("本期特码十码暂未存档。")

with st.expander("和值遗漏统计（00–27）", expanded=True):
    if omissions:
        st.write(omissions)
        st.caption("≥ 表示连续开奖记录内未见该和值。")
    else:
        st.info("暂无遗漏统计。")

st.subheader("最近 50 期开奖记录")
st.caption("✅ 成功 · ❌ 未中 · — 缺少预测存档")
st.dataframe(marked_rows, hide_index=True, use_container_width=True)
