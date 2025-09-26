"""
数据采集示例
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
    
    # 创建采集配置
    session_id = f"demo_session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    collection_config = DataCollectionConfig(
        session_id=session_id,
        modalities=["rgb", "depth", "imu"],
        fps=30,
        resolution={"rgb": (1920, 1080), "depth": (640, 480)},
        auto_labeling=True
    )
    
    try:
        # 开始采集
        logger.info(f"开始数据采集会话: {session_id}")
        await data_manager.start_collection(collection_config)
        
        # 采集30秒
        logger.info("采集30秒...")
        await asyncio.sleep(30)
        
        # 停止采集
        logger.info("停止采集...")
        stats = await data_manager.stop_collection(session_id)
        
        logger.info(f"采集完成! 统计信息: {stats}")
        
        # 查询数据
        logger.info("查询采集的数据...")
        results = await data_manager.query_data(
            session_ids=[session_id],
            limit=10
        )
        
        logger.info(f"找到 {len(results)} 条记录")
        for result in results[:5]:  # 显示前5条
            logger.info(f"  {result['frame_id']} - {result['timestamp']}")
            
        # 提取训练数据
        logger.info("提取训练数据...")
        output_path = await data_manager.extract_training_data(
            query_params={"session_ids": [session_id]},
            output_format="hdf5"
        )
        
        logger.info(f"训练数据已保存到: {output_path}")
        
    except Exception as e:
        logger.error(f"采集过程中发生错误: {e}")
        raise


if __name__ == "__main__":
    asyncio.run(main())