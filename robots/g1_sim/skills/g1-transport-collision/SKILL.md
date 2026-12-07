---
name: g1-transport-collision
description: 处理 Zero-HLM G1 Task1 手或物体碰撞桌面、篮沿等障碍后掉落的失败，规划有净空的组合运输动作。
metadata:
  version: '1.0'
  cause: transport_collision
  validation: method_only
---
# 运输碰撞修复

本类别为待验证方法。需要碰撞先于失去抓持的证据；仅速度突变不能确认碰撞。

恢复到接触发生前。查询障碍范围、物体姿态及手指位置；用物体整体和手指净空决定抬升、绕行、平移和下降，而非只看腕高。组合 `move_eef_to` 或支持的路径工具，每段核对抓持、实际跟踪和根部稳定。原策略已有足够净空和可继续状态时提前交接。

复盘记录第一接触、最小可证净空、掉落先后和实际路径，区分避碰成功与任务成功。`review_attempt` 归档本类别证据，尚未测试的路径只作候选。
