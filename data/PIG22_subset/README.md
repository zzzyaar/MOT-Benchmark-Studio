# PIG22 Subset 数据集说明

从 E:\PROJECT\PIG22\PIG22 抽取的子集：训练集 5 个视频（01-05），测试集 5 个视频（15-19）。

## 目录结构

```
PIG22_subset/
├── videos/                  # 原始视频 + 原始 DarkLabel 标注
│   ├── train/01~05/         # 每个文件夹含 xx.mp4、xx_gt.txt、record.txt
│   └── test/15~19/
├── images/train/01~05/img/  # 训练集抽帧图片（每视频 300 帧，共 1500 张）
│                             # 图片命名：xx_帧号.jpg（如 01_000000.jpg）
├── labels/train/01~05/      # YOLO 格式标签，与图片同名对应
└── classes.txt              # 类别列表
```

## 类别映射（YOLO class id）

| id | 类别 |
|----|------|
| 0  | eat   |
| 1  | lie   |
| 2  | other |
| 3  | stand |

## 标签格式

YOLO 格式：`class_id cx cy w h`，均为归一化到 0~1 的值（相对图片宽高）。

视频分辨率 2688x1012，5fps，每段 60 秒 / 300 帧。原始标注为 DarkLabel 格式：
`frame#,n,[id,x1,y1,x2,y2,label]...`（绝对像素坐标，左上角+右下角）。

共生成 1500 张图片、1500 个标签文件、16500 个目标框。
