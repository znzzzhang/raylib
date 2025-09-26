"""
具身智能数据管理系统主程序
"""

import asyncio
import logging
import yaml
import argparse
from pathlib import Path
from typing import Dict, Any

from src.core import DataManager
from src.api.server import create_app
from src.utils.validators import DataValidator

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict[str, Any]:
    """加载配置文件"""
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        return config
    except Exception as e:
        logger.error(f"Failed to load config from {config_path}: {e}")
        raise


async def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='具身智能数据管理系统')
    parser.add_argument('--config', '-c', 
                       default='config/default.yaml',
                       help='配置文件路径')
    parser.add_argument('--mode', '-m',
                       choices=['server', 'cli', 'test'],
                       default='server',
                       help='运行模式')
    parser.add_argument('--port', '-p',
                       type=int,
                       default=8000,
                       help='服务器端口')
    
    args = parser.parse_args()
    
    # 加载配置
    config = load_config(args.config)
    
    # 创建数据管理器
    data_manager = DataManager(config)
    
    if args.mode == 'server':
        # 启动Web服务器
        app = create_app(data_manager)
        import uvicorn
        uvicorn.run(app, host="0.0.0.0", port=args.port)
        
    elif args.mode == 'cli':
        # 命令行模式
        await cli_mode(data_manager)
        
    elif args.mode == 'test':
        # 测试模式
        await test_mode(data_manager)


async def cli_mode(data_manager: DataManager):
    """命令行模式"""
    print("具身智能数据管理系统 - CLI模式")
    print("输入 'help' 查看可用命令")
    
    while True:
        try:
            command = input("\n> ").strip().split()
            if not command:
                continue
                
            if command[0] == 'help':
                print_help()
            elif command[0] == 'start_collection':
                await start_collection_cli(data_manager, command[1:])
            elif command[0] == 'stop_collection':
                await stop_collection_cli(data_manager, command[1:])
            elif command[0] == 'query':
                await query_cli(data_manager, command[1:])
            elif command[0] == 'extract':
                await extract_cli(data_manager, command[1:])
            elif command[0] == 'stats':
                await stats_cli(data_manager, command[1:])
            elif command[0] == 'exit':
                break
            else:
                print(f"未知命令: {command[0]}")
                
        except KeyboardInterrupt:
            print("\n退出...")
            break
        except Exception as e:
            print(f"错误: {e}")


def print_help():
    """打印帮助信息"""
    help_text = """
可用命令:
  help                    - 显示此帮助信息
  start_collection <id>   - 开始数据采集会话
  stop_collection <id>    - 停止数据采集会话
  query [options]         - 查询数据
  extract [options]       - 提取训练数据
  stats [session_id]      - 显示统计信息
  exit                    - 退出程序
    """
    print(help_text)


async def start_collection_cli(data_manager: DataManager, args: list):
    """开始采集CLI命令"""
    if not args:
        print("请提供会话ID")
        return
        
    session_id = args[0]
    
    from src.core.data_manager import DataCollectionConfig
    config = DataCollectionConfig(session_id=session_id)
    
    try:
        result = await data_manager.start_collection(config)
        print(f"开始采集会话: {result}")
    except Exception as e:
        print(f"启动采集失败: {e}")


async def stop_collection_cli(data_manager: DataManager, args: list):
    """停止采集CLI命令"""
    if not args:
        print("请提供会话ID")
        return
        
    session_id = args[0]
    
    try:
        stats = await data_manager.stop_collection(session_id)
        print(f"停止采集会话: {session_id}")
        print(f"统计信息: {stats}")
    except Exception as e:
        print(f"停止采集失败: {e}")


async def query_cli(data_manager: DataManager, args: list):
    """查询CLI命令"""
    # 简化的查询接口
    try:
        results = await data_manager.query_data(limit=10)
        print(f"找到 {len(results)} 条记录:")
        for result in results:
            print(f"  {result['frame_id']} - {result['timestamp']}")
    except Exception as e:
        print(f"查询失败: {e}")


async def extract_cli(data_manager: DataManager, args: list):
    """提取CLI命令"""
    if not args:
        print("请提供输出格式 (hdf5, zarr, numpy)")
        return
        
    output_format = args[0]
    
    try:
        output_path = await data_manager.extract_training_data(
            query_params={},
            output_format=output_format
        )
        print(f"训练数据已提取到: {output_path}")
    except Exception as e:
        print(f"提取失败: {e}")


async def stats_cli(data_manager: DataManager, args: list):
    """统计CLI命令"""
    session_id = args[0] if args else None
    
    try:
        if session_id:
            stats = await data_manager.storage_manager.get_session_stats(session_id)
            print(f"会话 {session_id} 统计:")
            for key, value in stats.items():
                print(f"  {key}: {value}")
        else:
            # 全局统计
            stats = await data_manager.retrieval_engine.get_statistics()
            print("全局统计:")
            for key, value in stats.items():
                print(f"  {key}: {value}")
    except Exception as e:
        print(f"获取统计信息失败: {e}")


async def test_mode(data_manager: DataManager):
    """测试模式"""
    print("运行测试模式...")
    
    # 创建测试会话
    from src.core.data_manager import DataCollectionConfig
    config = DataCollectionConfig(
        session_id="test_session",
        modalities=["rgb", "depth"],
        fps=10
    )
    
    try:
        # 开始采集
        print("开始测试采集...")
        session_id = await data_manager.start_collection(config)
        print(f"测试会话ID: {session_id}")
        
        # 等待一段时间
        print("采集10秒...")
        await asyncio.sleep(10)
        
        # 停止采集
        print("停止采集...")
        stats = await data_manager.stop_collection(session_id)
        print(f"采集统计: {stats}")
        
        # 查询数据
        print("查询数据...")
        results = await data_manager.query_data(session_ids=[session_id])
        print(f"找到 {len(results)} 条记录")
        
        # 提取数据
        print("提取训练数据...")
        output_path = await data_manager.extract_training_data(
            query_params={"session_ids": [session_id]},
            output_format="hdf5"
        )
        print(f"训练数据已保存到: {output_path}")
        
        print("测试完成!")
        
    except Exception as e:
        print(f"测试失败: {e}")
        logger.exception("Test failed")


if __name__ == "__main__":
    asyncio.run(main())