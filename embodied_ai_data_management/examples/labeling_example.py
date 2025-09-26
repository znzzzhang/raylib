"""
标签管理示例
"""

import asyncio
import logging
import yaml
from datetime import datetime
from pathlib import Path

# 添加项目根目录到Python路径
import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.core import DataManager
from src.core.label_manager import ObjectLabel, BehaviorLabel, LabelType, LabelCategory
from src.core.data_manager import DataCollectionConfig

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


async def main():
    """主函数"""
    # 加载配置
    config_path = Path(__file__).parent.parent / "config" / "default.yaml"
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 创建数据管理器
    data_manager = DataManager(config)
    
    # 创建测试会话
    session_id = f"labeling_demo_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    collection_config = DataCollectionConfig(
        session_id=session_id,
        modalities=["rgb", "depth"],
        fps=10
    )
    
    try:
        # 开始采集
        logger.info(f"开始测试采集: {session_id}")
        await data_manager.start_collection(collection_config)
        
        # 采集10秒
        await asyncio.sleep(10)
        
        # 停止采集
        await data_manager.stop_collection(session_id)
        
        # 查询采集的帧
        results = await data_manager.query_data(
            session_ids=[session_id],
            limit=5
        )
        
        if not results:
            logger.error("没有找到采集的数据")
            return
            
        # 为第一个帧添加对象标签
        frame_id = results[0]['frame_id']
        logger.info(f"为帧 {frame_id} 添加对象标签...")
        
        # 创建对象标签
        object_labels = [
            ObjectLabel(
                object_id="person_1",
                category=LabelCategory.PERSON,
                bounding_box={
                    "x": 0.2, "y": 0.3, "width": 0.3, "height": 0.4
                },
                confidence=0.9,
                attributes={"age": "adult", "pose": "standing"}
            ),
            ObjectLabel(
                object_id="chair_1", 
                category=LabelCategory.FURNITURE,
                bounding_box={
                    "x": 0.6, "y": 0.5, "width": 0.2, "height": 0.3
                },
                confidence=0.8,
                attributes={"material": "wood", "color": "brown"}
            )
        ]
        
        # 添加对象标签
        success = await data_manager.label_manager.add_object_labels(
            frame_id, session_id, object_labels
        )
        
        if success:
            logger.info("对象标签添加成功")
        else:
            logger.error("对象标签添加失败")
            
        # 添加行为标签
        logger.info("添加行为标签...")
        behavior_labels = [
            BehaviorLabel(
                behavior_id="walking_1",
                category=LabelCategory.WALKING,
                start_frame=0,
                end_frame=5,
                participants=["person_1"],
                confidence=0.85,
                attributes={"speed": "normal", "direction": "forward"}
            ),
            BehaviorLabel(
                behavior_id="sitting_1",
                category=LabelCategory.SITTING,
                start_frame=6,
                end_frame=10,
                participants=["person_1"],
                confidence=0.9,
                attributes={"duration": "short"}
            )
        ]
        
        success = await data_manager.label_manager.add_behavior_labels(
            session_id, behavior_labels
        )
        
        if success:
            logger.info("行为标签添加成功")
        else:
            logger.error("行为标签添加失败")
            
        # 查询标签
        logger.info("查询帧标签...")
        frame_labels = await data_manager.label_manager.get_frame_labels(frame_id)
        logger.info(f"帧 {frame_id} 的标签:")
        for label in frame_labels:
            logger.info(f"  {label['type']}: {label['category']} = {label['value']} (置信度: {label['confidence']})")
            
        # 查询对象
        logger.info("查询帧中的对象...")
        objects = await data_manager.label_manager.get_objects_in_frame(frame_id)
        logger.info(f"帧 {frame_id} 中的对象:")
        for obj in objects:
            logger.info(f"  {obj.object_id}: {obj.category} (置信度: {obj.confidence})")
            
        # 查询行为
        logger.info("查询会话中的行为...")
        behaviors = await data_manager.label_manager.get_behaviors_in_session(session_id)
        logger.info(f"会话 {session_id} 中的行为:")
        for behavior in behaviors:
            logger.info(f"  {behavior.behavior_id}: {behavior.category} (帧 {behavior.start_frame}-{behavior.end_frame})")
            
        # 基于标签查询数据
        logger.info("基于标签查询数据...")
        labeled_results = await data_manager.query_data(
            session_ids=[session_id],
            labels={
                "categories": ["person"],
                "confidence_threshold": 0.8
            }
        )
        
        logger.info(f"找到 {len(labeled_results)} 条带有人物标签的记录")
        
    except Exception as e:
        logger.error(f"标签示例过程中发生错误: {e}")
        raise


if __name__ == "__main__":
    asyncio.run(main())