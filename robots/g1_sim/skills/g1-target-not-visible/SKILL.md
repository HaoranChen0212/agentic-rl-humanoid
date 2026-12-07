---
name: g1-target-not-visible
description: 处理 Zero-HLM G1 Task1 中真实策略输入未包含目标导致的失败，通过视野与站位调整帮助 VLA 继续。
metadata:
  version: '1.0'
  cause: target_not_visible
  validation: method_only
---
# 目标不可见修复

本类别为待验证方法。必须看 VLA 实际输入，区分遮挡、出画与渲染问题；第三视角看见目标不能证明策略看见。

用 oracle 物体和机器人位姿选择观察方向；按工具能力组合转腰或站位调整。每次核对 VLA 实际输入中目标是否出现、身体是否稳定、目标是否处于可接近范围。条件满足即可交给 VLA，不要求观察类修复额外替 VLA 完成抓取。该分支使用 task 目标；first_grasp 运行仍服从其抓取验证门控。

复盘分别记录可见性变化、几何变化和策略结果；同时变化不能证明成功由视野单独引起。`review_attempt` 保存本类别案例；没有真实策略输入证据时保留未确认归因。
