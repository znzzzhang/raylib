# 具身智能数据管理系统 - 快速开始指南

## 系统概述

本系统是一套专为具身智能应用设计的高性能数据管理解决方案，支持：

- ✅ **大数据量采集和存储** - 分层存储策略，最小化数据拷贝耗时
- ✅ **细粒度标签系统** - 支持帧级、对象级、行为级多维度标签
- ✅ **精确数据检索** - 基于标签的复杂查询，支持空间和时间过滤
- ✅ **便捷训练数据提取** - 一键提取指定标签的训练数据集

## 快速安装

### 1. 环境要求

- Python 3.8+
- Docker & Docker Compose
- 8GB+ 内存
- 50GB+ 磁盘空间

### 2. 一键安装

```bash
# 克隆项目
git clone <repository-url>
cd embodied_ai_data_management

# 运行安装脚本
python scripts/setup_storage.py
```

### 3. 启动服务

```bash
# 启动Web服务器
python main.py --mode server

# 或者运行测试
python main.py --mode test
```

## 核心功能演示

### 1. 数据采集

```python
import asyncio
from src.core import DataManager
from src.core.data_manager import DataCollectionConfig

async def collect_data():
    # 创建数据管理器
    data_manager = DataManager(config)
    
    # 配置采集参数
    config = DataCollectionConfig(
        session_id="demo_session",
        modalities=["rgb", "depth", "imu"],
        fps=30,
        auto_labeling=True
    )
    
    # 开始采集
    await data_manager.start_collection(config)
    
    # 采集30秒
    await asyncio.sleep(30)
    
    # 停止采集
    stats = await data_manager.stop_collection("demo_session")
    print(f"采集完成: {stats}")
```

### 2. 标签管理

```python
from src.core.label_manager import ObjectLabel, BehaviorLabel, LabelCategory

# 添加对象标签
object_labels = [
    ObjectLabel(
        object_id="person_1",
        category=LabelCategory.PERSON,
        bounding_box={"x": 0.2, "y": 0.3, "width": 0.3, "height": 0.4},
        confidence=0.9
    )
]

await data_manager.label_manager.add_object_labels(
    frame_id, session_id, object_labels
)

# 添加行为标签
behavior_labels = [
    BehaviorLabel(
        behavior_id="walking_1",
        category=LabelCategory.WALKING,
        start_frame=0,
        end_frame=10,
        participants=["person_1"],
        confidence=0.85
    )
]

await data_manager.label_manager.add_behavior_labels(
    session_id, behavior_labels
)
```

### 3. 数据检索

```python
# 基于标签查询
results = await data_manager.query_data(
    session_ids=["demo_session"],
    labels={
        "categories": ["person"],
        "confidence_threshold": 0.8
    },
    time_range=(start_time, end_time),
    limit=100
)

# 文本搜索
results = await data_manager.retrieval_engine.search_by_text(
    text_query="person walking",
    limit=50
)
```

### 4. 训练数据提取

```python
# 提取HDF5格式的训练数据
output_path = await data_manager.extract_training_data(
    query_params={
        "session_ids": ["demo_session"],
        "labels": {"categories": ["person"]}
    },
    output_format="hdf5"
)

print(f"训练数据已保存到: {output_path}")
```

## API使用示例

### 启动API服务器

```bash
python main.py --mode server --port 8000
```

访问 http://localhost:8000/docs 查看API文档

### 创建采集会话

```bash
curl -X POST "http://localhost:8000/api/v1/data/sessions" \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "my_session",
    "modalities": ["rgb", "depth"],
    "fps": 30
  }'
```

### 添加标签

```bash
curl -X POST "http://localhost:8000/api/v1/labels/frames/frame_001" \
  -H "Content-Type: application/json" \
  -d '[
    {
      "frame_id": "frame_001",
      "session_id": "my_session",
      "label_type": "object_level",
      "category": "person",
      "value": "person_1",
      "confidence": 0.9,
      "spatial_info": {
        "bounding_box": {"x": 0.2, "y": 0.3, "width": 0.3, "height": 0.4}
      }
    }
  ]'
```

### 查询数据

```bash
curl -X POST "http://localhost:8000/api/v1/retrieval/query" \
  -H "Content-Type: application/json" \
  -d '{
    "session_ids": ["my_session"],
    "categories": ["person"],
    "confidence_threshold": 0.8,
    "limit": 100
  }'
```

### 提取训练数据

```bash
curl -X POST "http://localhost:8000/api/v1/data/extract" \
  -H "Content-Type: application/json" \
  -d '{
    "query_params": {
      "session_ids": ["my_session"],
      "categories": ["person"]
    },
    "output_format": "hdf5"
  }'
```

## 配置说明

### 存储配置

编辑 `config/default.yaml` 文件：

```yaml
storage:
  redis:
    host: "localhost"
    port: 6379
  clickhouse:
    host: "localhost"
    port: 8123
  minio:
    endpoint: "localhost:9000"
    access_key: "minioadmin"
    secret_key: "minioadmin"
```

### 性能调优

```yaml
# 增加缓存大小
storage:
  redis:
    ttl: 7200  # 2小时

# 调整压缩级别
collection:
  compression:
    quality: 90  # 更高质量
    algorithm: "lz4"

# 增加并行度
extraction:
  parallel:
    max_workers: 8
```

## 监控和运维

### 查看系统状态

```bash
# 健康检查
curl http://localhost:8000/health

# 统计信息
curl http://localhost:8000/api/v1/retrieval/statistics
```

### 日志查看

```bash
# 查看应用日志
tail -f logs/embodied_ai_data.log

# 查看Docker服务日志
docker-compose logs -f
```

### 数据清理

```python
# 清理旧数据（30天前）
await data_manager.storage_manager.cleanup_old_data(days=30)

# 清理查询缓存
await data_manager.retrieval_engine.clear_cache()
```

## 故障排除

### 常见问题

1. **服务启动失败**
   ```bash
   # 检查Docker服务状态
   docker-compose ps
   
   # 重启服务
   docker-compose restart
   ```

2. **连接超时**
   ```bash
   # 检查端口占用
   netstat -tlnp | grep :8000
   
   # 检查防火墙设置
   sudo ufw status
   ```

3. **存储空间不足**
   ```bash
   # 清理Docker数据
   docker system prune -a
   
   # 清理旧数据
   python -c "from src.core import DataManager; import asyncio; asyncio.run(DataManager({}).storage_manager.cleanup_old_data(7))"
   ```

### 性能优化

1. **增加内存**
   - Redis: 修改 `docker-compose.yml` 中的内存限制
   - Elasticsearch: 调整 `ES_JAVA_OPTS` 参数

2. **优化存储**
   - 调整压缩级别
   - 使用SSD存储
   - 启用数据分片

3. **调整并发**
   - 增加工作线程数
   - 调整缓冲区大小
   - 优化批处理大小

## 扩展功能

### 自定义标签类型

```python
from src.core.label_manager import LabelCategory

# 添加自定义类别
class CustomCategory(LabelCategory):
    CUSTOM_OBJECT = "custom_object"
    CUSTOM_BEHAVIOR = "custom_behavior"
```

### 自定义数据模态

```python
# 在数据采集配置中添加新模态
config = DataCollectionConfig(
    session_id="custom_session",
    modalities=["rgb", "depth", "custom_sensor"],
    # ... 其他配置
)
```

### 集成外部系统

```python
# 集成ROS2
import rclpy
from sensor_msgs.msg import Image

# 集成OpenCV
import cv2

# 集成PyTorch
import torch
```

## 技术支持

- 📖 **详细文档**: [docs/architecture.md](docs/architecture.md)
- 🐛 **问题反馈**: 提交Issue
- 💬 **技术交流**: 加入讨论群
- 📧 **联系方式**: 发送邮件

## 许可证

本项目采用 MIT 许可证，详见 [LICENSE](LICENSE) 文件。