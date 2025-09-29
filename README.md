# YOLOv5 ONNX 推理项目

本项目演示了如何使用官方 YOLOv5 项目导出的 ONNX 模型文件进行推理，并通过 `detect.py` 脚本完成图像目标检测与结果可视化。

---

## 📦 项目结构说明
```text
my_yolov5s/
├── yolov5s.onnx # 已导出的 ONNX 模型文件
├── detect.py # 推理脚本（官方 YOLOv5 detect.py）
├── models/ # 模型结构支持文件夹（保留了common.py等）
├── utils/ # YOLOv5 官方工具函数模块
├── data/
│ └── images/
│ └── bus.jpg # 测试用图片
├── requirements.txt # Python依赖包清单
└── README.md # 本说明文档
```


## ⚙️ 环境配置与推理



```bash
# 创建并激活虚拟环境
conda create -n yolov5-onnx python=3.9 -y
conda activate yolov5-onnx
然后安装依赖：
# 使用 requirements.txt 安装依赖
pip install -r requirements.txt
pip install torch onnx onnxruntime numpy opencv-python

🚀 推理命令（ONNX 模型）
使用如下命令运行 ONNX 推理并输出结果图像：

#yolov5s模型
python detect.py --weights yolov5s.onnx --source data/images/bus.jpg --img 640 --conf 0.25
#yolov5n模型
python detect.py --weights yolov5n.onnx --source data/images/bus.jpg --img 640 --conf 0.25

参数说明：

--weights：加载 ONNX 模型路径

--source：输入图像路径（也可以是文件夹、摄像头）

--img：输入图像尺寸（默认 640）

--conf：置信度阈值（默认 0.25）

```
## 🖼️ 可视化结果
推理完成后，检测结果图片会自动保存在如下目录中：

runs/detect/exp/
打开该文件夹查看目标检测结果图片
### 公交车
<img src="runs/detect/exp2/bus.jpg" alt="公交车" height="400"/>

### 人群
<img src="runs/detect/exp3/qunzong.jpg" alt="人群" width="1000"/>



---



# 预处理（Preprocess）


 

| 参数       | 类型            | 说明                 | 注意事项                                                                                                                              |
| -------- | ------------- | ------------------ | --------------------------------------------------------------------------------------------------------------------------------- |
| `im`     | numpy.ndarray | dataloader 返回的图像数据 | 通常为 `(C,H,W)` 或 `(H,W,C)`，uint8 或 float32。若来自 OpenCV 读取原始图像，则需先 letterbox / resize / transpose / BGR->RGB / HWC->CHW / normalize。 |
| `device` | torch.device  | 模型运行设备             | GPU/CPU；在 C 端可以忽略或映射为对应的硬件内存分配。                                                                                                   |
| `fp16`   | bool          | 是否使用半精度            | 如果目标硬件不支持 float16，可设为 False。                                                                                                      |


1、letterbox 缩放

    保持宽高比，将原图缩放到模型输入尺寸，并在两侧填充。
    
    公式：
    
    r = min(new_h / h0, new_w / w0)
    new_unpad_w = round(w0 * r)
    new_unpad_h = round(h0 * r)
    dw = (new_w - new_unpad_w)/2
    dh = (new_h - new_unpad_h)/2
    
    
    C 实现时需注意整数/浮点运算顺序。

2、通道顺序转换

    BGR → RGB
    
    HWC → CHW
    
    Python/Numpy 索引 vs C 内存布局（行主序/列主序）需保持一致。

3、归一化

    uint8 → float32 / float16
    
    除以 255.0

4、Batch 维度

    模型输入要求 (B,C,H,W)，C端实现可固定 B=1。
# 后处理

| 参数             | 类型                           | 说明                              | 注意事项                                    |
| -------------- | ---------------------------- | ------------------------------- | --------------------------------------- |
| `pred`         | torch.Tensor / list\[tensor] | 模型输出，shape=(B,N,5+num\_classes) | N=候选框数量，5=\[x,y,w,h,obj\_conf]，后续列为类别概率 |
| `im_shape`     | tuple                        | 模型输入图像大小 (H\_in, W\_in)         | 用于 scale\_boxes 计算 gain/padding         |
| `im0s`         | ndarray 或 list\[ndarray]     | 原始图像                            | 用于将坐标映射回原始尺寸                            |
| `conf_thres`   | float                        | 置信度阈值                           | 过滤低置信度框                                 |
| `iou_thres`    | float                        | NMS IoU 阈值                      | IoU > iou\_thres 时剔除重叠框                 |
| `classes`      | list\[int] 或 None            | 类别过滤                            | None 表示不过滤                              |
| `agnostic_nms` | bool                         | 是否忽略类别做 NMS                     | True 表示所有类别统一做 NMS                      |
| `max_det`      | int                          | 每张图最大检测数量                       | 超出则丢弃置信度最低的框                            |


1、NMS 实现

    IoU 计算：IoU = area(intersection)/area(union)
    
    保留最高分框，剔除与其 IoU > iou_thres 的框
    
    类别无关 NMS 需将类别忽略

2、坐标映射（scale_boxes）

    对每个检测框，将模型输入尺寸坐标映射回原图：
    
    x1 = (x1 - pad_w)/gain
    y1 = (y1 - pad_h)/gain
    x2 = (x2 - pad_w)/gain
    y2 = (y2 - pad_h)/gain
    
    
    并裁剪在 [0, width-1] / [0, height-1] 范围内

