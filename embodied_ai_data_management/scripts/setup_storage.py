"""
存储环境设置脚本
"""

import asyncio
import logging
import yaml
import subprocess
import sys
from pathlib import Path

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def run_command(command: str, description: str) -> bool:
    """运行命令"""
    logger.info(f"执行: {description}")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        logger.info(f"成功: {description}")
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"失败: {description}")
        logger.error(f"错误: {e.stderr}")
        return False


def setup_docker_services():
    """设置Docker服务"""
    logger.info("设置Docker服务...")
    
    # 创建docker-compose.yml
    docker_compose_content = """
version: '3.8'

services:
  redis:
    image: redis:7-alpine
    ports:
      - "6379:6379"
    command: redis-server --appendonly yes
    volumes:
      - redis_data:/data

  clickhouse:
    image: clickhouse/clickhouse-server:latest
    ports:
      - "8123:8123"
      - "9000:9000"
    environment:
      CLICKHOUSE_DB: embodied_ai
      CLICKHOUSE_USER: default
      CLICKHOUSE_PASSWORD: ""
    volumes:
      - clickhouse_data:/var/lib/clickhouse

  elasticsearch:
    image: docker.elastic.co/elasticsearch/elasticsearch:8.8.0
    ports:
      - "9200:9200"
    environment:
      - discovery.type=single-node
      - xpack.security.enabled=false
      - "ES_JAVA_OPTS=-Xms512m -Xmx512m"
    volumes:
      - elasticsearch_data:/usr/share/elasticsearch/data

  minio:
    image: minio/minio:latest
    ports:
      - "9001:9000"
      - "9002:9001"
    environment:
      MINIO_ROOT_USER: minioadmin
      MINIO_ROOT_PASSWORD: minioadmin
    command: server /data --console-address ":9001"
    volumes:
      - minio_data:/data

volumes:
  redis_data:
  clickhouse_data:
  elasticsearch_data:
  minio_data:
"""
    
    with open("docker-compose.yml", "w") as f:
        f.write(docker_compose_content)
    
    # 启动服务
    if not run_command("docker-compose up -d", "启动Docker服务"):
        return False
        
    # 等待服务启动
    logger.info("等待服务启动...")
    import time
    time.sleep(30)
    
    return True


def setup_python_environment():
    """设置Python环境"""
    logger.info("设置Python环境...")
    
    # 安装依赖
    if not run_command("pip install -r requirements.txt", "安装Python依赖"):
        return False
        
    return True


def test_connections():
    """测试连接"""
    logger.info("测试服务连接...")
    
    try:
        import redis
        import clickhouse_connect
        from minio import Minio
        from elasticsearch import Elasticsearch
        
        # 测试Redis
        try:
            r = redis.Redis(host='localhost', port=6379, db=0)
            r.ping()
            logger.info("✓ Redis连接成功")
        except Exception as e:
            logger.error(f"✗ Redis连接失败: {e}")
            return False
            
        # 测试ClickHouse
        try:
            client = clickhouse_connect.get_client(host='localhost', port=8123)
            client.command("SELECT 1")
            logger.info("✓ ClickHouse连接成功")
        except Exception as e:
            logger.error(f"✗ ClickHouse连接失败: {e}")
            return False
            
        # 测试MinIO
        try:
            minio_client = Minio(
                'localhost:9000',
                access_key='minioadmin',
                secret_key='minioadmin',
                secure=False
            )
            minio_client.list_buckets()
            logger.info("✓ MinIO连接成功")
        except Exception as e:
            logger.error(f"✗ MinIO连接失败: {e}")
            return False
            
        # 测试Elasticsearch
        try:
            es = Elasticsearch([{'host': 'localhost', 'port': 9200}])
            es.ping()
            logger.info("✓ Elasticsearch连接成功")
        except Exception as e:
            logger.error(f"✗ Elasticsearch连接失败: {e}")
            return False
            
        return True
        
    except ImportError as e:
        logger.error(f"缺少依赖: {e}")
        return False


def create_directories():
    """创建必要的目录"""
    logger.info("创建目录结构...")
    
    directories = [
        "logs",
        "data",
        "extracted_data",
        "keys"
    ]
    
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
        logger.info(f"创建目录: {directory}")


def main():
    """主函数"""
    logger.info("开始设置具身智能数据管理系统...")
    
    # 检查Docker是否安装
    if not run_command("docker --version", "检查Docker"):
        logger.error("请先安装Docker")
        return False
        
    if not run_command("docker-compose --version", "检查Docker Compose"):
        logger.error("请先安装Docker Compose")
        return False
    
    # 创建目录
    create_directories()
    
    # 设置Python环境
    if not setup_python_environment():
        logger.error("Python环境设置失败")
        return False
    
    # 设置Docker服务
    if not setup_docker_services():
        logger.error("Docker服务设置失败")
        return False
    
    # 测试连接
    if not test_connections():
        logger.error("服务连接测试失败")
        return False
    
    logger.info("✓ 设置完成!")
    logger.info("")
    logger.info("下一步:")
    logger.info("1. 运行 'python main.py --mode server' 启动Web服务器")
    logger.info("2. 运行 'python main.py --mode test' 进行测试")
    logger.info("3. 访问 http://localhost:8000/docs 查看API文档")
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)