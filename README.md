如何通过深度学习yolvo11模型训练RDD道路裂缝数据集 通过训练的道路病害检测数据集  建立深度学习yolov11道路病害检测系统 坑洞报警
@[toc]


RDD2022，道路瑕疵数据集，两万多张图片、、，txt格式，已经划分好训练集和验证集，可直接训练
图片2万张左右 训练集:验证集是7:3。一共四类D00纵向裂缝 D10横向裂缝 D20网状裂缝 D40坑洞


![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/7b1506067e804345ac0d6abef4081653.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/edb8bd9e619b4e5a9bc6acd57c63a15f.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/8d41d45f080946a7add1d745e8c4f3ac.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/678f6504b7d640c28fa540b2e8785923.png)
使用 YOLOv11 进行训练。来训练RDD2022道路瑕疵数据集，并构建一个基于深度学习的道路裂缝检测系统。此外，我将提供如何在检测到特定类别（例如坑洞D40）时触发报警的示例代码。

### 环境搭建

#### 1. 安装CUDA驱动
确保你的显卡支持CUDA，并安装相应的CUDA驱动程序。你可以访问NVIDIA官网下载与你的显卡和操作系统匹配的CUDA驱动。

#### 2. 安装Anaconda
从[Anaconda官网](https://www.anaconda.com/products/distribution)下载并安装Anaconda。这是一个开源的Python发行版，它包含了大量科学计算、数据分析和机器学习相关的库。

#### 3. 创建Python虚拟环境
打开Anaconda Prompt（或命令行工具），创建一个新的虚拟环境：
```bash
conda create -n road_damage_detection python=3.9
conda activate road_damage_detection
```

#### 4. 安装必要的依赖项
在激活的虚拟环境中，安装所需的Python包：
```bash
pip install torch torchvision torchaudio
pip install ultralytics
pip install opencv-python-headless PyQt5 numpy matplotlib
```
注意：如果需要GPU加速，请确保安装了对应的CUDA版本的PyTorch。

### 数据准备与预处理

请确保你的数据集已经按照以下结构组织：

```
rdd2022_dataset/
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```

每个图像文件（`.jpg` 或 `.png`）对应一个 `.txt` 标注文件，每行表示一个目标：  
`class_id x_center y_center width height`（归一化坐标）

### 创建 `data.yaml` 配置文件

在项目根目录下创建 `data.yaml` 文件，内容如下：

```yaml
train: ./rdd2022_dataset/images/train
val: ./rdd2022_dataset/images/val

nc: 4
names: ['D00', 'D10', 'D20', 'D40']
```

### 使用YOLOv8进行训练

首先，确保你已经安装了Ultralytics YOLOv8：
```bash
pip install ultralytics
```

然后，运行以下命令开始训练模型。你可以根据自己的需求调整参数。
```bash
yolo task=detect mode=train model=yolov8s.yaml data=data.yaml epochs=200 imgsz=640 batch=16
```
- `model=yolov8s.yaml`：指定要使用的YOLOv8模型架构（如`s`代表small）。
- `epochs=200`：设置训练周期数。
- `batch=16`：设置批量大小。
- `imgsz=640`：设置输入图像尺寸。

### 推理与部署

加载训练好的模型并对新图片或视频进行预测：
```python
from ultralytics import YOLO

# 加载训练好的模型
model = YOLO('runs/detect/train/weights/best.pt')  # 替换为你的模型路径

# 对一张图片进行预测
results = model('path_to_your_image.jpg')

# 或者对视频进行预测
results = model('path_to_your_video.mp4')
```

### 性能评估

可以使用验证集来评估模型性能：
```bash
yolo task=detect mode=val model=runs/detect/train/weights/best.pt data=data.yaml
```

### 模型导出

如果你想将模型导出以用于其他平台，可以使用如下命令：
```bash
yolo export model=runs/detect/train/weights/best.pt format=onnx
```

### 构建检测系统并实现遇见坑洞报警

为了基于训练好的权重建立检测系统，并在检测到“坑洞”类别时发出警报，我们可以构建一个简单的图形用户界面（GUI）。这里提供了一个使用PyQt5的例子，并添加了遇到坑洞类别时的报警功能：

```python
import sys
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QPushButton, QFileDialog, QVBoxLayout, QWidget, QMessageBox
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import Qt
from ultralytics import YOLO
import cv2
import numpy as np

class DetectionApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("道路裂缝检测系统")
        self.setGeometry(100, 100, 800, 600)

        self.model = YOLO('runs/detect/train/weights/best.pt')  # 替换为你自己的best.pt路径

        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout()

        self.image_label = QLabel("上传图片", self)
        self.image_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.image_label)

        upload_btn = QPushButton("上传图片", self)
        upload_btn.clicked.connect(self.upload_image)
        layout.addWidget(upload_btn)

        detect_btn = QPushButton("开始检测", self)
        detect_btn.clicked.connect(self.run_detection)
        layout.addWidget(detect_btn)

        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)

    def upload_image(self):
        fname, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Image files (*.jpg *.png)")
        if fname:
            self.current_image_path = fname
            pixmap = QPixmap(fname).scaled(self.image_label.width(), self.image_label.height(), Qt.KeepAspectRatio)
            self.image_label.setPixmap(pixmap)

    def run_detection(self):
        results = self.model(self.current_image_path)
        image = cv2.imread(self.current_image_path)
        alert = False

        for result in results:
            boxes = result.boxes.xyxy.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy()

            for box, conf, cls in zip(boxes, confidences, classes):
                x1, y1, x2, y2 = map(int, box)
                label = f"{result.names[int(cls)]} {conf:.2f}"
                color = (0, 255, 0) if int(cls) == 0 else (0, 0, 255)
                
                # 如果检测到坑洞（D40）
                if int(cls) == 3:  # 假设D40是第4类（索引为3）
                    alert = True
                
                cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
                cv2.putText(image, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        if alert:
            QMessageBox.warning(self, "警告", "检测到坑洞！")

        height, width, channel = image.shape
        bytes_per_line = 3 * width
        q_img = QImage(image.data, width, height, bytes_per_line, QImage.Format_RGB888).rgbSwapped()
        pixmap = QPixmap.fromImage(q_img).scaled(self.image_label.width(), self.image_label.height(), Qt.KeepAspectRatio)
        self.image_label.setPixmap(pixmap)

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = DetectionApp()
    window.show()
    sys.exit(app.exec_())
```

使用YOLOv11训练RDD2022道路瑕疵数据集，并基于训练好的模型构建一套包含遇见坑洞报警功能的检测系统。
