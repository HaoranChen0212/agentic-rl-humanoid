---
name: g1-placement-misaligned
description: 处理 Zero-HLM G1 Task1 在目标外主动放置的失败，调整持物相对目标的姿态和释放位置。
metadata:
  version: '1.0'
  cause: placement_misaligned
  validation: method_only
---
# 放置错位修复

本类别为待验证方法。先确认目标外下降是主动放置，而非滑落或碰撞。

查询目标、物体、腕和障碍范围。必要时先抬升脱离障碍，再平移和转腕对齐，随后受控下降；确认物体整体而非腕原点已处于可放置区域。原策略已具备继续条件时交回，或按当前授权完成释放。

复盘记录相对目标误差、障碍净空、实际释放、原生成功和续跑表现。`review_attempt` 将本类别案例与待验证改进分开保存，避免将一次成功坐标作为通用目标。
