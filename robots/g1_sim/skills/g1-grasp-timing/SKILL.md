---
name: g1-grasp-timing
description: 处理 Zero-HLM G1 Task1 已归因为闭手过早或过晚的抓取失败，核对接近和实际闭合的时序。
metadata:
  version: '1.0'
  cause: grasp_timing
  validation: method_only
---
# 闭手时机修复

这是待验证的类别方法，尚无本技能的独立成功案例。先用连续轨迹和图像核对接近、命令闭手、实际手指闭合与物体响应；位置错位应同时检查抓取错位类别。

读取当前物体、腕和手指状态。组合 `move_eef_to` / `rotate_wrist` 调整接近与姿态，在夹持区域已包住目标截面后闭手；不要仅把原闭手时刻前移或后移固定帧数。按当前 first_grasp 约定一次闭手，抬升后 `verify_grasp` 通过才交回 VLA。

复盘记录闭手前的相对几何、命令到实际闭合的延迟、首次有效抬升与掉落时刻。把“更早闭手”之类建议标为待验证；`review_attempt` 按本类别保存结果，下次计划读取同类别更新。
