#!/usr/bin/env python3
"""Quarterly breakdown: compare timing state measurements vs actual market history.

For each quarter, shows:
  1. State distribution under different calibration methods
  2. Key market events in that quarter (ground truth)
  3. Stress score timeline
  4. Judgment: does the measurement match reality?

Usage:
    cd /Users/yanlu/Documents/MC-JEPA/MC-JEPA
    ../../.venv/bin/python tools/backtest/experiment_quarterly.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from tools.backtest.timing import TimingStateMachine, TimingSignals, TimingState
from tools.backtest.experiment_timing import (
    load_anomaly_scores,
    derive_market_signals,
    make_ablated_machine,
    run_timing_experiment,
    calibrate_thresholds_percentile,
    calibrate_thresholds_gmm,
    calibrate_thresholds_kde,
    calibrate_thresholds_evt,
    apply_calibrated_thresholds,
)

# ============================================================
# Ground truth: known market events by quarter
# ============================================================

MARKET_HISTORY = {
    "2021Q1": {
        "period": "2021-01 to 2021-03",
        "events": [
            "Jan-Feb: 抱团股(茅台/宁德/医药)见顶，春节后(2/18)抱团瓦解，抱团股暴跌",
            "Feb 18: 上证-2.5%，创业板-4.5%，'抱团瓦解'标志性日子",
            "Mar: 美债收益率飙升引发全球成长股调整，A股持续弱势",
            "Overall: 高估值成长股大幅回撤，市场风格从'抱团'转向'分化'",
        ],
        "actual_stress": "HIGH — 抱团瓦解是2021年最重要的市场事件",
        "expected_state": "ELEVATED/STRESS in Feb-Mar",
    },
    "2021Q2": {
        "period": "2021-04 to 2021-06",
        "events": [
            "Apr-May: 市场企稳，结构性行情，新能源/半导体开始走强",
            "Jun: 平稳过渡，无系统性风险事件",
            "Overall: 相对平 calm Quarter，结构性机会而非系统性风险",
        ],
        "actual_stress": "LOW — 相对平稳的结构性行情",
        "expected_state": "mostly NORMAL",
    },
    "2024Q1": {
        "period": "2024-01 to 2024-03",
        "events": [
            "Jan: '雪球产品敲入'潮，微盘股/小盘股暴跌，量化基金受损",
            "Feb 2-6: 微盘股持续暴跌，多只雪球产品敲入，市场恐慌",
            "Feb 6: '国家队'明确入场，汇金增持ETF，市场企稳",
            "Feb-Mar: 大盘股(红利/央企)抱团，小盘股持续阴跌",
            "Mar: 两会维稳，市场逐渐修复",
            "Overall:极端分化 — 大盘股抱团 vs 小盘股崩盘",
        ],
        "actual_stress": "VERY HIGH — 雪球敲入+微盘股崩盘是2024年最 severe 事件",
        "expected_state": "STRESS/CRISIS in Jan-Feb",
    },
    "2024Q2": {
        "period": "2024-04 to 2024-06",
        "events": [
            "Apr: 增量资金枯竭，大盘缩量阴跌",
            "May: 资金抱团红利/防御板块(电力/运营商/银行)，成长股持续承压",
            "Jun: 缩量阴跌延续，市场交投清淡，赚钱效应极差",
            "Overall: '增量枯竭+缩量阴跌+红利抱团' — 用户描述的'严重反常'季度",
        ],
        "actual_stress": "HIGH — 用户确认的'严重反常'季度",
        "expected_state": "ELEVATED/STRESS throughout",
    },
    "2024Q3": {
        "period": "2024-07 to 2024-09",
        "events": [
            "Jul-Aug: 延续Q2弱势，缩量阴跌，市场极度低迷",
            "Sep 14-23: 极度缩量，地量频现，市场接近冰点",
            "Sep 24: '924'重磅政策 — 降准降息+房地产利好，市场暴涨",
            "Sep 26-30: 连续大涨，成交量历史天量",
            "Overall: 前半月极弱 + 末周爆炸性上涨 = 极端波动",
        ],
        "actual_stress": "EXTREME — 冰点到天量的剧烈转变",
        "expected_state": "STRESS in Jul-mid-Sep, then CRISIS (volatility) in late Sep",
    },
    "2024Q4": {
        "period": "2024-10 to 2024-12",
        "events": [
            "Oct: '924'行情延续但分化，10/8大跌后进入宽幅震荡",
            "Nov: 震荡消化，政策预期与基本面博弈",
            "Dec: 年末机构排名，市场相对平稳",
            "Overall: 高波动震荡市，从单边上涨转向宽幅震荡",
        ],
        "actual_stress": "MEDIUM-HIGH — 高波动但方向性较弱",
        "expected_state": "ELEVATED with occasional STRESS",
    },
}


def get_quarter(date_int: int) -> str:
    """Convert YYYYMMDD to quarter string like '2024Q1'."""
    year = date_int // 10000
    month = (date_int // 100) % 100
    quarter = (month - 1) // 3 + 1
    return f"{year}Q{quarter}"


def main() -> None:
    print("=" * 80)
    print("  Quarterly Ground Truth Validation")
    print("  Comparing timing state measurements vs actual market history")
    print("=" * 80)

    all_scores = load_anomaly_scores()

    # Collect all stress scores for calibration
    all_stress = []
    all_daily = {}
    for period_name, scores_df in all_scores.items():
        daily = derive_market_signals(scores_df, horizon=240)
        daily["quarter"] = daily["date"].apply(get_quarter)
        all_daily[period_name] = daily

        machine = make_ablated_machine()
        result = run_timing_experiment(daily, machine, horizon=240)
        all_stress.extend(result["stress_score"].tolist())

    all_stress = np.array(all_stress)

    # Calibration methods to compare
    methods = {
        "Fixed (20/40/65)": {
            "threshold_elevated": 20.0, "threshold_stress": 40.0, "threshold_crisis": 65.0,
        },
        "Percentile P75/90/97": calibrate_thresholds_percentile(all_stress, 0.75, 0.90, 0.97),
        "GMM (4 comp)": calibrate_thresholds_gmm(all_stress, n_components=4),
        "EVT": calibrate_thresholds_evt(all_stress, 0.75, 0.90, 0.99),
    }

    # Process each quarter
    all_results = {}
    for period_name, daily in all_daily.items():
        for quarter, q_daily in daily.groupby("quarter"):
            if quarter not in all_results:
                all_results[quarter] = {"daily": q_daily, "period": period_name}

    # Sort quarters
    quarters = sorted(all_results.keys())

    for quarter in quarters:
        info = MARKET_HISTORY.get(quarter, {})
        q_daily = all_results[quarter]["daily"]
        period = all_results[quarter]["period"]

        print(f"\n{'='*80}")
        print(f"  {quarter} ({info.get('period', 'unknown')}) — from {period}")
        print(f"{'='*80}")

        # Ground truth
        print(f"\n  📰 Ground Truth — Actual Market Events:")
        for event in info.get("events", ["No data"]):
            print(f"     • {event}")
        print(f"\n  📊 Actual stress level: {info.get('actual_stress', 'unknown')}")
        print(f"  🎯 Expected state: {info.get('expected_state', 'unknown')}")

        # Run each calibration method
        print(f"\n  📐 Measurements under different calibrations:")
        print(f"  {'Method':<25s} {'NORMAL':>8s} {'ELEVATED':>9s} {'STRESS':>7s} {'CRISIS':>7s} {'MeanStress':>11s} {'MaxStress':>10s}")
        print(f"  {'-'*85}")

        for method_name, thresholds in methods.items():
            machine = make_ablated_machine()
            apply_calibrated_thresholds(machine, thresholds)
            result = run_timing_experiment(q_daily, machine, horizon=240)
            counts = result["state"].value_counts()
            total = len(result)
            print(f"  {method_name:<25s} "
                  f"{counts.get('NORMAL',0)/total*100:>7.1f}% "
                  f"{counts.get('ELEVATED',0)/total*100:>8.1f}% "
                  f"{counts.get('STRESS',0)/total*100:>6.1f}% "
                  f"{counts.get('CRISIS',0)/total*100:>6.1f}% "
                  f"{result['stress_score'].mean():>11.1f} "
                  f"{result['stress_score'].max():>10.1f}")

        # Stress score timeline (weekly summary)
        machine = make_ablated_machine()
        apply_calibrated_thresholds(machine, methods["GMM (4 comp)"])
        result = run_timing_experiment(q_daily, machine, horizon=240)

        print(f"\n  📈 Stress timeline (GMM calibration, weekly max):")
        result["week"] = result["date_ts"].dt.isocalendar().week
        weekly = result.groupby("week").agg(
            max_stress=("stress_score", "max"),
            mean_stress=("stress_score", "mean"),
            dominant_state=("state", lambda x: x.mode().iloc[0]),
        )
        for week, row in weekly.iterrows():
            state_icon = {"NORMAL": "🟢", "ELEVATED": "🟡", "STRESS": "🟠", "CRISIS": "🔴"}[row["dominant_state"]]
            bar = "█" * int(row["max_stress"] / 2)
            print(f"     W{week:02d} {state_icon} max={row['max_stress']:5.1f} mean={row['mean_stress']:5.1f} {bar}")

        # Judgment
        print(f"\n  ⚖️  Judgment:")
        gmm_machine = make_ablated_machine()
        apply_calibrated_thresholds(gmm_machine, methods["GMM (4 comp)"])
        gmm_result = run_timing_experiment(q_daily, gmm_machine, horizon=240)
        gmm_counts = gmm_result["state"].value_counts()
        total = len(gmm_result)
        stress_pct = (gmm_counts.get("STRESS", 0) + gmm_counts.get("CRISIS", 0)) / total * 100

        expected = info.get("expected_state", "")
        if "STRESS" in expected or "CRISIS" in expected:
            if stress_pct > 15:
                print(f"     ✅ GMM measurement ({stress_pct:.0f}% STRESS+CRISIS) MATCHES expected high stress")
            else:
                print(f"     ⚠️  GMM measurement ({stress_pct:.0f}% STRESS+CRISIS) may UNDERESTIMATE expected high stress")
        elif "NORMAL" in expected:
            normal_pct = gmm_counts.get("NORMAL", 0) / total * 100
            if normal_pct > 70:
                print(f"     ✅ GMM measurement ({normal_pct:.0f}% NORMAL) MATCHES expected calm")
            else:
                print(f"     ⚠️  GMM measurement ({normal_pct:.0f}% NORMAL) may OVERESTIMATE stress vs expected calm")

    # Summary: which method best matches ground truth?
    print(f"\n{'='*80}")
    print("  Summary: Method vs Ground Truth Alignment")
    print(f"{'='*80}")

    print(f"\n  {'Quarter':<10s} {'Actual':<20s} {'Fixed':<15s} {'P75/90/97':<15s} {'GMM':<15s} {'EVT':<15s}")
    print(f"  {'-'*80}")

    for quarter in quarters:
        info = MARKET_HISTORY.get(quarter, {})
        actual = info.get("actual_stress", "unknown")[:18]
        q_daily = all_results[quarter]["daily"]

        row = f"  {quarter:<10s} {actual:<20s}"
        for method_name, thresholds in methods.items():
            machine = make_ablated_machine()
            apply_calibrated_thresholds(machine, thresholds)
            result = run_timing_experiment(q_daily, machine, horizon=240)
            counts = result["state"].value_counts()
            total = len(result)
            s_c_pct = (counts.get("STRESS", 0) + counts.get("CRISIS", 0)) / total * 100
            row += f" {s_c_pct:>13.0f}%"
        print(row)

    print(f"\n  (Values = % of days classified as STRESS+CRISIS)")


if __name__ == "__main__":
    main()
