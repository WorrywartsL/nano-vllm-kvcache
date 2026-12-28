# 固定到达与释放轨迹

在项目根目录运行，标准输出就是 CSV。

```bash
python3 -B scripts/request_replay.py --seed 7 --count 4
python3 -B tests/test_request_replay.py
```

每个 tick 到达一个请求，偶数 ID 持有 3 tick，奇数 ID 持有 2 tick。每四个请求中的第三个访问独立扫描前缀，其余共享 A 和 A/B。种子仅控制唯一尾块的标签，换种子不会改变共享关系。块名包含完整路径，以免不同父块的 B 被合并。

同刻先释放再到达，同类按 rid 升序。每行记录事件后的请求数 active、被引用的不同逻辑块数 live_blocks 和 A 的持有者数 ref_A。默认轨迹在 tick 2 有 7 个活跃块。tick 3 先后释放 0、1，再接入 3，ref_A 依次为 1、0、1。tick 5 全部归零。

这是无容量限制的开环引用对照。引用归零不表示缓存已被淘汰。接入有限容量后，排队请求要从实际开始服务时算持有时长，不能提前释放。比较淘汰策略时固定同一份输入，另从管理器记录实际复用和 CPU 耗时。
