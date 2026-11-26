# CloudWalk 贷款违约预测：WOE逻辑回归与LightGBM对照

基于688,998笔匿名贷款、1,105个特征，完成数据审计、训练集特征筛选、双模型本地对照、LightGBM参数实验和Kaggle测试集提交。

最终模型 **LGB001**：本地验证 **AUC 0.82297 / KS 0.48723**；Kaggle公榜 **AUC 0.73115**（用户回报）。实验已经结束，项目已发布至[公开GitHub仓库](https://github.com/mashmello93/cloudwalk-credit-risk-modeling)。

## 数据与评估口径

- 来源：[CloudWalk Kaggle比赛](https://www.kaggle.com/competitions/large-scale-loan-repayment-modeling-challenge/data)。请从官方页面自行下载train.csv和test.csv，放入data/，数据不随仓库分发。
- 训练688,998行，测试36,324行，1,105列匿名数值特征。id仅用于关联，不参与建模。
- 官方label：1=还清，0=违约；内部target=1-label：1=违约。原训练集违约率约8.33%。
- 本地采用random_state=42的80%/20%分层随机划分：训练551,198行，验证137,800行。
- 官方测试集在时间上晚于训练集。本地没有可靠的可用时间字段，随机验证不能替代时间外验证。
- 提交列为id,prediction，prediction填写还清概率1-p_default，保留连续概率。

## 方法与结果

LR特征筛选：1,105列 → IV≥0.02保留703列 → 每箱占比≥1%、违约笔数≥20保留432列 → WOE绝对相关系数>0.9时按IV去重，保留329列。拟合及筛选使用训练子集，验证集复用规则。

LR001使用329列WOE；LightGBM基线使用1,105列原始特征，LGB007使用329列原始特征。LGB001采用学习率0.05、31叶、最佳984轮。

| 实验 | 主要变化 | 验证AUC | 验证KS |
| --- | --- | ---: | ---: |
| LR001 | WOE＋L2逻辑回归基准 | 0.77930 | 0.41488 |
| **LGB001** | **学习率0.05，31叶，全特征** | **0.82297** | **0.48723** |
| LGB002 | 15叶 | 0.82130 | 0.48353 |
| LGB003 | 45叶 | 0.82249 | 0.48314 |
| LGB004 | 学习率0.01，最多1,000轮 | 0.81501 | 0.47353 |
| LGB005 | 学习率0.03，最多1,000轮 | 0.82194 | 0.48571 |
| LGB006 | 基于LGB004，最多2,000轮 | 0.82145 | 0.48287 |
| LGB007 | 基于LGB001，使用329列 | 0.81774 | 0.47939 |

LGB001相对LR001的本地AUC增加约0.04367。特征精简实验降低了训练成本，但未提高验证区分度。以上实验共用固定验证集，未验证小幅差异的统计显著性。LR测试集预测结果不纳入本项目正式报告。

## 仓库目录与上传范围

```text
notebook/
  01_data_audit.ipynb       数据审计与固定划分
  02_prepare_features.ipynb IV、WOE与相关性筛选
  03_train_models.ipynb    LR、LGB基线及叶子数实验
  03b_lgb_tuning.ipynb     学习率、轮数与特征范围实验
  04_predict_test.ipynb    LGB001预测与提交文件
README.md                 项目概览与数据来源
requirements.txt          本机已使用的直接依赖版本
实验日志.md               参数与实验过程
复现说明.md               运行顺序、输入输出与验收范围
项目总结.md               方法、结果和局限
```

以上为仓库上传内容。`data/`、`models/`、本地Notebook备份、`agent.md`、`Notebook结果.md`及简历草稿保留在本地，不随仓库上传。本地`.gitignore`用于控制白名单，也不上传。

首次获取仓库后，需要自行下载官方数据放入`data/`，并按运行顺序生成中间数据和模型。仓库不附预训练模型，不能仅下载仓库就直接运行04。

## 环境准备

本机Python 3.11.15，VS Code使用dl_gpu内核；LightGBM实际采用CPU训练。建议另建项目环境，避免改变其他项目依赖。

```powershell
conda create -n cloudwalk python=3.11 -y
conda activate cloudwalk
python -m pip install -r requirements.txt
python -m ipykernel install --user --name cloudwalk --display-name "Python (cloudwalk)"
New-Item -ItemType Directory -Force data
```

在VS Code中打开整个项目文件夹，选择新内核，从项目根目录或notebook目录启动。Notebook会自动定位根目录。使用原dl_gpu环境时也可继续运行，不必重新安装已满足的依赖。

## 如何运行

**复用本地已有模型预测：** 模型不随仓库上传。已有模型时，准备data/test.csv及models/LGB001_model.txt、LGB001_metadata.json，新内核中从上到下运行04。输出data/LGB001_test_predictions.parquet和data/submission_LGB001.csv；重复运行会覆盖同名结果。仅上传预测CSV。

**从原始数据重建：** 按01 → 02 → 03 → 03b → 04运行，详细输入输出和分段恢复见[复现说明](复现说明.md)。03b是可选的完整参数实验回放；复现主模型预测不需要重跑03b。

全量训练流程包含多次CSV扫描和逐列统计，建议约16 GiB内存并预留至少20 GiB磁盘作为起始预算，实际以原始数据和中间产物占用为准。每个Notebook使用独立内核，完成后关闭上一内核释放内存。

## 局限

本地验证AUC比公榜高约0.09182。可能涉及时间与客群分布变化，以及多轮调参对固定验证集的适应；原因尚未验证。公榜只覆盖部分测试样本，不等于完整测试集或最终私榜。

特征匿名，业务语义及申请时点可用性难以独立核实。漂移诊断、概率校准、策略收益和正式评分卡解释尚未完成。数据来源页标示CC BY-NC 4.0，使用与分发应遵守官方许可及比赛规则；仓库不附原始贷款数据。

## 当前验收范围

交付整理中对Notebook执行了结构与语法检查，并检查保存模型的预测链路；全量重新训练和全新环境安装尚未验收。具体检查结果见复现说明，未宣称已实现一键复现或生产上线。
