---
name: g1-premature-release
description: 处理 Zero-HLM G1 Task1 已抓起但在目标放置区域外过早松手的失败，调整运输、下降和释放时机。
metadata:
  version: '1.0'
  cause: premature_release
  validation: method_only
---
# 过早松手修复

本类别为待验证方法。核对实际开手、物体下降与目标相对位置；被碰掉或夹持滑脱应使用对应类别。

恢复到松手前仍持物的状态。按物体整体相对目标的姿态，组合抬升净空、平移、下降和必要的腕姿调整。位置与接触条件合适后再释放，或在已有正确放置条件时交回 VLA。不要仅凭物体中心越过篮沿就自动开手。

复盘分开记录释放时刻、释放位置、手物分离和任务原生成功。原生成功仍是任务判据。`review_attempt` 保存本类别结果与候选时机调整。
