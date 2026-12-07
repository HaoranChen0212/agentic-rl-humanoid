---
name: g1-target-out-of-reach
description: 处理 Zero-HLM G1 Task1 在当前姿态下目标不可达的失败，组合站位、腰部和手臂动作恢复可抓取条件。
metadata:
  version: '1.0'
  cause: target_out_of_reach
  validation: method_only
---
# 目标不可达修复

本类别为待验证方法。一次 IK 不收敛或腕到物体距离大，不能单独证明不可达。核对目标坐标系、关节限制、当前身体姿态、末端方向和碰撞净空。

先尝试可达的腕方向或接近路径；仍需调整时，用已配置的 `move_root` 做短程站位修正，或组合 `rotate_waist` / `execute_upper_body`。腰关节角与根部朝向不同。检查实际到位、稳定性和手物变化，重新查询物体位姿、求 IK、对齐、闭手和抬升，再验证并交回 VLA。

记录可达性检查、站位或腰部的预期与实际变化、IK 误差以及局部抓稳和原生结果。根部动作不得因为存在工具就默认加入；已知纯根部转向尚需单独验证。`review_attempt` 将结果归入本类别，后续按实际证据更新。
