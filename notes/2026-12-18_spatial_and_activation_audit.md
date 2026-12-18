# 2026-12-18 核查记录：spatial multi-omics 与 activation analysis

路径约定：`One_Shifting/...` 相对 `/dcs10/hongkai/data/yhu1`；`RES` = `/dcs11/hongkai/data/yhu1/One_Shifting_Results/spatial`；`PF` = `/dcs11/hongkai/data/yhu1/One_Shifting_Results/Paper_Figures`。
核查用的临时脚本在 session scratchpad，未保存到项目。

---

## Part A. Spatial multi-omics 数据处理与分析（只读核查）

### A1. 数据来源与观测单位

| | HumanBrain_50um | HumanMelanoma_SlideTags |
|---|---|---|
| 项目内来源 | 复制自 `/dcs05/hongkai/data/kle31/SpatialPred/data/Coprofiling_RNA_ATAC_Rong_Fan/human_brain/`（md5 见 `One_Shifting_data/spatial/raw/COPY_MANIFEST.txt`） | 复制自 `/dcs05/hongkai/data/kle31/SpatialPred/data/Slide_tags/` |
| accession | 文件名 GSM6206884（fragments、spatial）、GSM6206885（RNA）；GEO series **待确认**（检索提示 GSE205181，未核实） | 无；Single Cell Portal 格式，SCP accession **待确认**；metadata：10x multiome、lymph node、melanoma、donor human_melanoma1 |
| 文献依据 | 同目录 Kedi Le 硕士论文 PDF §3.1 引 Zhang et al. 2023（“2500 spatial locations”） | 同 PDF §3.2 引 Russell et al. 2024（“2535 spatial locations, 10 cell types”） |
| 观测单位 | spot；50 µm 来自样本名与 Zhang 原文（pixel 50 µm）；2500 = 50×50，全部 in_tissue | 细胞核（依据为 Slide-tags 原文，项目文件未写 nucleus） |
| 技术名称 | 代码注释称 “DBiT”（step1:63）；建议沿用原文 spatial ATAC–RNA-seq | 代码注释称 “cellranger-arc 2.0.2”（step1:151），**版本待确认** |

- Zhang D, …, Fan R. *Nature* 616, 113–122 (2023). doi:10.1038/s41586-023-05795-1
- Russell AJC, …, Chen F. *Nature* 625, 101–109 (2024). doi:10.1038/s41586-023-06837-4（Publisher Correction doi:10.1038/s41586-023-06961-1）

### A2. 数量

| 阶段 | Brain | Melanoma | 证据 |
|---|---|---|---|
| 原始 | RNA 29,293 genes × 2,500 spots | 10x 90,052 features × 5,704 barcodes | `/dcs07/hongkai/data/yhu1/One_Shifting_Results/logs/pre_spatial_37972929.out` |
| 有坐标 / RNA–ATAC 配对 | 2,500 | 2,535 | 同上 |
| loader 后 | 2,500 × 16,653 genes | 2,535 × 16,451 genes | `/dcs11/hongkai/data/yhu1/One_Shifting_Results/logs/submit_multi_37973522_0.out` |
| 模型 QC 后 | 细胞 2,500（未删）；基因 11,806（RNA 输入）/ 12,484（ATAC 输入），交集 9,887 | 细胞 2,535（未删）；基因 12,045 / 12,340，交集 10,240 | `RES/*_INPUT_*/*/Count_Matrix_norm_by_no_norm.feather` |

### A3. 构建流程

调度：`One_Shifting/submit_all_steps_6.sh:20-33` → `myproject/pre_spatial_step1_atac_matrix.R` → `myproject/pre_spatial_step2_build_h5ad.py`；之后 `R/load_rna_atac_from_h5ad.R`（由 `sbatch/submit_multiomics_on_JHPCE_setup.sh:66-69` 调用）。

- **Brain RNA**：GEO 表（step2:108-125）；修复 977 个 `-`→`.` 的基因名（step1:124-147）。
- **Brain ATAC**：`Signac::FeatureMatrix`（Signac 1.16.0）在 `/dcs07/hongkai/data/mjiang/scMultiomics/utils/ENCODE_human_mouse_DHS_noY.rda` 的 DHS 上计数（step1:104-107）；DHS 3,584,137（无 chrY，step1:49 assert）→ 去 blacklist_hg38_unified（910 区域）后 3,576,085（step1:113-116）；fragment barcode 去 `-1`（step1:82,119）。
- **Melanoma RNA**：10x Gene Expression，Ensembl ID（step2:166-178）。
- **Melanoma ATAC**：10x `Peaks` 53,451 → 去非标准 contig + chrY 77、去 blacklist 111 → 53,263（step1:175-186）。来源目录中无 melanoma fragment 文件（已 `find` 确认）；`HumanMelanomaMultiome_atac.csv.gz` 是 peak×cell 矩阵，未使用。原文是否公开 fragments **待确认**。
- **Genome**：DHS/blacklist/EnsDb v86 为 hg38；h5ad `genome="GRCh38"` 是常量（step2:43），brain fragments 的参考基因组**待确认**。
- **Gene activity**（两数据集同一函数）：EnsDb.Hsapiens.v86；每个 gene_name 取 min start–max end（gene body），按 strand 上游延伸 2 kb，start ≥ 1，标准染色体（loader:99-150）；重叠 feature 计数求和，一个 peak 可计入多个基因（loader:154-174）。
- **匹配**：melanoma Ensembl→symbol，丢弃无映射/重复（36,601→33,969，loader:65-84）；`_`→`-`（loader:87,181）；基因交集（184）、细胞交集（192）；保留两模态均非零的基因（229）；V2 按 V1 基因/细胞顺序对齐（`R/run_build_norm_filter_pipeline.R:66-73`）。
- **只保留有坐标的细胞**：melanoma 在 step1:169-176、step2:160-168；brain 全部有坐标（step2:137-138 assert）。

### A4. QC 与模型输入

与 32 个主 benchmark 样本同一 worker/config（`sbatch/submit_1_HCA_ENCODE_10x_samples.sh:5,40-41` → `inst/scripts/run_pbmc_general_mse_reverse.sh:66-74`）：
1. loader：两模态均非零的基因；
2. 基因：V1 ≥2 个细胞非零（pipeline:76）；V1 gene lib size ≥ p25 且 >0（`cut_df_pct.R:33-37`）；
3. 细胞：只删 V1 全零/全 NA（pipeline:155-177），实际未删；
4. 训练 threshold=1 仅去全零基因（`Step2_train_VAE.py:378-379`），无效果。

两个方向分别过滤 → 基因集不同（见 A2）。输入为 cells × genes；V1 按 post-filter lib size × N normalize（`normalize_and_save.R:113-123`），再在 Python 中 transform；reference V2 为 raw、no_norm/no_trans（config:19-20）。

**空间坐标**仅用于确定 melanoma 细胞集合；写入 `obsm["spatial"]`（step2:81）但 loader 只读 X/var/obs_names（loader:48-53），全项目无其他引用 → 未用于训练、normalization 选择、评估或可视化。

### A5. Reconstruction benchmark

- 2 数据集 × 2 方向 × 3 模型 × 6 trans × 5 norm = **360/360 完成**，plots_summary 无 NA；per-sample 汇总表各 36 行，无重复。
- 重跑记录：melanoma Transformer RNA 输入 CPU 作业 37975170 于 12-10 取消、GPU 作业 38016384 重跑完成；melanoma VAE ATAC 输入重跑（37978982）；melanoma VAE RNA 输入原日志因文件名复用被覆盖（结果完整）。
- 超参数：spatial 120 个与主 benchmark 1,920 个 `final_config_*.json` 一致（lr 1e-4、batch 64、seed 42、single_config；VAE/DCA 4096-1024-32；Transformer n_tokens 32, d_model 64, nhead 4, 1 层, ffn 128, dropout 0.1）。90/10 细胞划分，V1 val_loss early stopping（patience 10，≤100 epoch），再全细胞重训（`Step2_train_VAE.py:636-646`）；不使用 reference。
- 反变换（`R/run_correlation_scatter_reverse.R`）：先反 trans（L74-90）再反 norm（L95-113），lib size 取 V1 `lib_sizes.csv`（L232-253），模式 `v1_recon_reverse_trans_norm`（L393-399），**不截断负值**（与主 benchmark 相同）。
- 相关：每个基因跨细胞；r_recon = cor(V2 raw, recon)，r_input = cor(V2 raw, V1 raw)；absolute = mean r_recon，relative = mean(r_input − r_recon)（图中显示其相反数）；4 位小数（L612-613）；sd=0 或样本 ≤1 → NA（`col_cor_generic.R:15-23`）→ 置 0 并计入均值。

### A6. Normalization 选择与排名

- 与 Figure 2 同一代码：`Step_post_summary_bubble_table.R` → `select_best_norm.R:9-31` → `plot_summary_bubble_table.R:35-43`（per-sample table_df）→ 作图脚本。
- 按 dataset × 方向 × 模型 × 相关类型 × transformation 选择；rank(ties=min) 相加 + tiebreaker + 文件顺序（no_norm>1e6>1e5>1e4>1e3）。144 组中 1 组平手（brain ATAC Transformer Pearson count+1：no_norm 与 1e5 均 0.2735 → no_norm），tiebreaker 从未起作用；r_input 常数使两个 rank 冗余（同主 benchmark）。
- 两个数据集等权平均；bars = 3 模型 × 2 相关类型平均 combined rank，**Pearson 与 Spearman 图的 bars 相同**；颜色范围两图共用。
- Bar 排序（小=好）：RNA 输入 sqrt+1 4.17 < log2(count+2) 4.67 < count+1 5.00 < log2 9.00 < no_trans 9.33 < sqrt 9.83；ATAC 输入 count+1 3.33 < log2(count+2) 5.33 < sqrt+1 5.50 < no_trans 7.83 < log2 9.33 < sqrt 10.67。
- **paired reference 同时用于选择和评估，且在训练细胞上评估 → 不是独立测试。**

### A7. 与 ShiftFormer 区分

- 当前 spatial bubble plot = 三个重建模型 + reference-informed 选择，与 ShiftFormer 无关。
- spatial ShiftFormer/baseline 另成一套：`sbatch/submit_5_spatial_baseline_ShiftFormer.sh`、`sbatch/task/run_spatial_baseline_ShiftFormer_one_sample_array.sh:124-150`；默认规则 a=2.048、b=0.781；**负值截断**；输出 `RES/<sample>_INPUT_<mod>/{ShiftFormer,scVI,DCA,SAVER}/`；Pearson N：Brain RNA 1e4、Brain ATAC 1e5、Melanoma RNA 1e5、Melanoma ATAC 1e4。未找到论文图脚本，是否入论文**待确认**。

### A8. 与主 benchmark 的差异

1. melanoma 用 ARC peaks 而非 DHS；
2. 细胞集合上游定义不同（brain 全部 spot；melanoma 有坐标的已发表细胞）；
3. brain 基因名修复、无 Ensembl ID；
4. 只有 2 个数据集，平均 rank 平手多（见 Part B）；
5. 主 benchmark 10-16~11-27 运行，spatial 12-08~12-11，训练脚本此间有修改（超参数一致；Transformer 旧版 gelu 路径是否完全等价**待确认**）；spatial Transformer 多数 CPU、melanoma RNA 输入 GPU，主 benchmark 硬件**待确认**。

---

## Part B. Bubble plot 平手（tie）处理

### B1. 为什么会平手

bubble size 来自“名次的平均”：每样本名次只取 1–6（或 .5），平均值取值离散，容易碰撞。例：Figure 2 ATAC 输入 VAE Pearson，count+1 与 sqrt 在 32 个样本中名次互有高低，名次总和都为 136.5，平均 4.265625（各样本 mean r 不同，只是名次层面巧合）。

平手数量（平均 rank 相同、在同一 x 组内）：
- spatial（2 样本）：28 组；
- 主 Figure 2（32 样本）：2 组（上述 ATAC VAE Pearson，两个块）；RNA 0；
- activation 敏感性（5 样本）：relu ATAC 6 / RNA 4，gelu ATAC 6 / RNA 2，leaky_relu ATAC 1 / RNA 1。

原代码 `ties.method = "first"` 按字母序强行分名次，无数据依据。

### B2. 当前状态（已实施）

- `One_Shifting/R/figures/average_rna_atac_bubble_plot.R`：**已恢复为 12-14 原版**（与备份逐字节一致），Figure 2 和 activation 敏感性仍用 `"first"`。
- 新建 `One_Shifting/R/figures/spatial_rna_atac_bubble_plot.R`：原脚本副本，仅 L1-4 注释 + L440-442 改为 `ties.method = "average"`。
- `One_Shifting/sbatch/figures/submit_figures.sh` L245-252：spatial 调用改用新脚本，参数同原来。
- 用户接受：平手占第 1 名时该列没有最大 bubble。
- 新图：`PF/spatial/`；原图备份：`PF/spatial_backup_ties_first_20261218/`。

### B3. 验证

- 28 组平手成员获得相同新名次；88 行未平手名次不变；除 bubble rank 外作图数据完全一致；5 个汇总 csv 与备份逐字节相同；bars 不变。
- 主 Figure 2、relu 敏感性：新旧脚本输出逐字节相同；`PF/One_shifting_sample_eg/` 未被覆盖。

### B4. 待决定（与老师确认后再改）

是否把 Figure 2 和 activation 敏感性也统一改为 `"average"`。影响：Figure 2 仅 ATAC Pearson 图中 VAE 的 count+1、sqrt 两个 bubble（4/5 → 4.5）；敏感性图共 20 处平手，部分在第 1/2 名（最大 bubble 会消失）。

### B5. 建议 caption（论文未修改；`Thesis_Paper/` 中未找到现有 caption）

> Bubble plots summarize reconstruction performance across the two spatial multi-omics datasets (HumanBrain_50um and HumanMelanoma_SlideTags), with RNA or gene activity as the model input. For each dataset, model and correlation type, the normalization was selected per transformation using the paired reference, and the six transformations were ranked within each model. Ranks were averaged across the two datasets with equal weight. Bubble size shows the ranking of transformations by this across-sample average rank within each model and correlation type, separately for mean (r_recon − r_input) (left, blue) and mean r_recon (right, orange); transformations with equal average rank are shown as tied, with the same bubble size. Bubble color shows the across-sample average of mean (r_recon − r_input) or mean r_recon. Bars show each transformation's average combined rank across the three models and both correlation types, so the same bars appear in the Pearson and Spearman panels.

---

## Part C. Activation analysis 完成情况

五个样本（`submit_figures.sh` 参数 `"4,15;1,5;1"`）：HSB5871、KTBpool12、ENCSR056LAM、ENCSR128ZLB、10k_PBMC_Multiome_nextgem_Chromium_Controller。每个 model × activation 应有 300 组合（5 × 2 输入 × 6 × 5）。

| 模型 | relu | gelu | leaky_relu |
|---|---|---|---|
| VAE | 300 | 300 | 300 |
| DCA_mse | 300 | 300 | 300 |
| Transformer | **291** | 300 | **289** |

缺失全部是 **norm = 1e6 × (no_trans 或 count+1)**：
- ReLU（9）：KTBpool12-RNA-no_trans；KTBpool12-ATAC-no_trans、count+1；ENCSR056LAM-RNA-no_trans、count+1；ENCSR056LAM-ATAC-no_trans、count+1；ENCSR128ZLB-ATAC-no_trans、count+1。
- leaky_ReLU（11）：KTBpool12-RNA/ATAC 的 no_trans、count+1；ENCSR056LAM-RNA/ATAC 的 no_trans、count+1；ENCSR128ZLB-RNA-no_trans；10k_PBMC-RNA-no_trans、ATAC-no_trans。

原因：输入值量级最大（~1e6），训练发散（如 KTBpool12 RNA pass 1 val_loss = 146950），全细胞最终模型重建出现 NaN/Inf，`One_Shifting/myproject/Step2_train_Transformer_denoise.py:212-214` 抛出 ValueError，因此无 reconstruct 文件。日志如 `/dcs11/hongkai/data/yhu1/One_Shifting_Results/HCA/AAA_logs/submit_HCA_gpu_Transformer_denoise_relu__KTBpool12_0.out` 第 184 行；各日志 `NaN/Inf in reconstruction` 计数之和 ReLU 9、leaky_ReLU 11，与缺失一致。

对图的直接影响：`select_best_norm.R` 只在存在的 norm 中选，每个汇总表 Transformer 仍有 12 行；作图脚本敏感性模式不检查 norm 候选数，因此图静默生成，这些 transformation 只从 4 个 norm 中选择（GELU 在同组合中常选 1e6）。

## Part D. 失败组合对 activation 排名的影响（共同成功 norm 重算）

方法：对每个样本 × 输入 × 模型 × 相关类型 × transformation，只保留三种 activation 都成功的 norm（只影响 Transformer，相当于相关组合中三种 activation 都去掉 1e6），按原代码重算选择、排名、平均、bars 和 bubble。复现原结果与 `PF/gelu_leaky_relu/` 的 6 个已发表平均表比对：0 处不一致。

| 输入 | activation | 改变的 norm 选择 | bar 排序 |
|---|---|---|---|
| RNA | ReLU | 4 | 不变（数值也不变） |
| RNA | GELU | 8 | 不变；log2 8.80→8.73、sqrt 10.07→10.00、no_trans 10.20→10.33 |
| RNA | leaky_ReLU | 0 | 不变 |
| ATAC | ReLU | 0 | 不变 |
| ATAC | GELU | 6 | 不变（数值也不变） |
| ATAC | leaky_ReLU | 2 | 不变（数值也不变） |

唯一名次变化：RNA 输入 GELU-Transformer Pearson，4 个样本 no_trans 由 1e6 改选 1e5（如 KTBpool12 mean r 0.0856→0.0489）；平均名次 no_trans 5.6→6.0、sqrt 5.2→5.0、log2 4.2→4.0；先后顺序不变 → bubble 大小不变，仅 no_trans 颜色略浅。

**结论：20 个失败组合不改变任何 activation 的 transformation 排序或 bubble 大小顺序。**

建议表述：ReLU 和 leaky_ReLU 版 Transformer 在 20 个 no_trans/count+1 × 1e6 组合上训练发散（重建出现 NaN），视为不可用；仅在三种 activation 都成功的 normalization 上重算，transformation 排序不变。
