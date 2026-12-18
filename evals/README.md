# 评测使用说明

在项目根目录安装 `requirements.txt` 与 `requirements-dev.txt` 后，可运行以下评测。

| 评测 | 无模型模式 | 说明 |
| --- | --- | --- |
| 工具契约 | `python -m evals.run_contract_evals --dry-run` | 检查代表性请求的工具调用契约 |
| RAG 检索 | `python -m evals.run_benchmark --suite rag --mode retrieval` | 固定知识片段的证据命中 |
| 工具组件 | `python -m evals.run_benchmark --suite tools --mode replay` | 模拟模型输出与工具执行流程 |
| Text-to-SQL | `python -m evals.run_sql_evals --mode reference` | 数据导入、SQL 校验、执行及结果一致性 |

```bash
python -m evals.run_benchmark --mode validate
python -m evals.run_contract_evals --dry-run
python -m evals.run_sql_evals --mode reference
```

真实模型评测需要模型 API 配置，并可能产生费用。参见 [RAG 与工具评测](benchmark/README.md) 和 [SQL 评测](sql/README.md)。输出写入 `evals/results/`，不纳入版本控制。

开发用例不是经过独立人工审定的最终测试集；参考流程回放不代表模型理解的真实准确率。
