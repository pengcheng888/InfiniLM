# Moore S5000 RoPE warp 优化 skip-FFN 复测总结

日期：2026-12-08

## 1. 结论

本轮将 InfiniCore 精确切换到 `e6687bf`（`approve moore rope by warp`），完整重编译并安装后，重跑了 Moore S5000 TP=1 skip-FFN 的 4 个 `prefill-direct` case 和 4 个 `decode-direct` case。

结论：

1. **Prefill 收益明确。** 同 batch 全量对比下，`prefill-direct` 吞吐几何平均提升 `15.53%`。
2. 4096 / batch=1 的 prefill 延迟从 `161.208 ms` 降到 `142.011 ms`，节省 `19.197 ms`，与 RoPE 单测报告预测的 36 层约 `20 ms` 节省量级一致。
3. **Decode 收益不明确。** decode peak 变化为 `0.972x ~ 1.018x`，同 batch 几何平均 `0.999x`；decode 每步每序列只有 1 个 token，RoPE 工作量远小于 prefill，预期收益本来就有限。
4. 本轮 decode 512 部分小 batch 出现间歇性长尾，`batch=1` 的 avg 被 p95/p99 长尾拉高；因此 RoPE 结论主要依据 prefill 和稳定的 peak 数据，不依据 decode batch=1 avg。

## 2. 编译与安装

```bash
cd /workspace/InfiniCore
git switch --detach e6687bf
source scripts/set_env_linux.sh
xmake build _infinicore
xmake install
xmake install _infinicore

cd /workspace/InfiniLM
./build_infinilm.sh
```

安装后的关键产物时间：

```text
/root/.infini/lib/libinfinicore_cpp_api.so  2026-12-08 10:07:59
/root/.infini/lib/libinfiniop.so            2026-12-08 10:08:01
/workspace/InfiniLM/python/infinilm/lib/_infinilm.cpython-310-x86_64-linux-gnu.so 2026-12-08 10:09:09
```

运行时环境：

| 项目 | 值 |
|---|---|
| InfiniCore | `e6687bf` |
| InfiniLM | `de82d8f` |
| mate | `0.2.8.post2` AOT exact |
| GPU | Moore S5000，物理 GPU 1 |
| 模型 | Qwen3-8B |
| Attention | `flash-attn` |
| TP | 1 |
| KV cache | paged，block size 256 |
| Warmup / repeats | 3 / 30 |
| FFN | `skip_ffn=true` 源码级测试开关 |

## 3. Prefill peak 对比

数据来源：

```text
旧基线数值已记录在：rope-optimization-peaks.csv
新数据：peaks.csv
```

| Input | 旧最佳 batch | 新最佳 batch | 旧吞吐 | 新吞吐 | 新 / 旧 |
|---:|---:|---:|---:|---:|---:|
| 512 | 7 | 7 | 29,600.53 | 34,834.88 | 1.177x |
| 1024 | 2 | 5 | 28,637.66 | 33,666.37 | 1.176x |
| 2048 | 2 | 1 | 27,477.20 | 31,904.55 | 1.161x |
| 4096 | 1 | 1 | 25,408.17 | 28,842.87 | 1.135x |

同 input、同 batch 的 32 个 prefill 数据点中，吞吐几何平均：

```text
new / old = 1.1553x
```

4096 / batch=1：

| 指标 | 旧 | 新 | 变化 |
|---|---:|---:|---:|
| avg latency | 161.208 ms | 142.011 ms | -19.197 ms |
| throughput | 25,408.17 tok/s | 28,842.87 tok/s | 1.135x |

这与 `fix-qwen3-rope-moore/README.md` 中 4096-token 36 层预计节省约 `20 ms` 的结论一致。

## 4. Decode peak 对比

| Input | 旧最佳 batch | 新最佳 batch | 旧吞吐 | 新吞吐 | 新 / 旧 |
|---:|---:|---:|---:|---:|---:|
| 512 | 250 | 256 | 4,711.47 | 4,795.67 | 1.018x |
| 1024 | 189 | 189 | 3,105.52 | 3,155.89 | 1.016x |
| 2048 | 126 | 126 | 1,861.48 | 1,877.16 | 1.008x |
| 4096 | 63 | 62 | 1,021.35 | 992.45 | 0.972x |

decode peak 变化均在 `2%` 以内，不能证明有实质 RoPE 收益。原因：

1. decode 每序列每步只有 1 个 query token，RoPE 处理行数远小于 prefill。
2. decode-direct 是 graph replay 路径，非 attention/RoPE 的固定开销占比更高。
3. 本轮 decode 512 小 batch 存在长尾，avg 不适合作为 RoPE 收益判据。

## 5. 与 MetaX 的相对变化

RoPE 优化后，Moore prefill 与 MetaX 的差距明显收窄：

| Input | 旧 Moore / MetaX | 新 Moore / MetaX |
|---:|---:|---:|
| 512 | 0.683x | 0.804x |
| 1024 | 0.663x | 0.780x |
| 2048 | 0.693x | 0.804x |
| 4096 | 0.786x | 0.892x |

decode 相对 MetaX 仍约 `0.54x ~ 0.59x`，变化很小。

## 6. GPU 状态与数据有效性

按用户指定，本轮全部 case 使用物理 GPU 1。测试开始时 GPU 1 计算利用率为 `0%`，但存在外部 TP8 进程 PID `1479771` 留下的 `107 MiB` 上下文；按用户指定继续执行，并将空闲阈值放宽为“利用率 0%、上下文不超过 256 MiB”。测试期间抽样显示该外部进程在 GPU 1 上 GPU 利用率为 `0%`。

测试结束后：

```text
GPU 1 utilization = 0%
GPU 1 memory     = 0 MiB
GPU 1 process    = none
```

8 个 JSONL 行数全部等于理论值：

| Case | 理论行数 | 实测行数 |
|---|---:|---:|
| prefill 512 / 1024 / 2048 | 257 | 257 |
| prefill 4096 | 129 | 129 |
| decode 512 | 32,257 | 32,257 |
| decode 1024 | 24,193 | 24,193 |
| decode 2048 | 16,129 | 16,129 |
| decode 4096 | 8,065 | 8,065 |

## 7. 数据文件

- 全量同 batch 对比：`rope-optimization-comparison.csv`
- peak 对比：`rope-optimization-peaks.csv`
- 本轮原始 JSONL：`benchmark-*.jsonl`
- 本轮原始 log：`benchmark-*.log`、`benchmark-all-20261208.log`
- GPU 监控：`benchmark-gpu-monitor-20261208.log`、`benchmark-process-monitor-20261208.log`
