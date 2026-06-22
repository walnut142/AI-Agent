# 数据库连接模块
# 支持 MySQL / PostgreSQL 连接、SQL查询、表浏览，统一封装为 DataFrame
#
# 架构设计：
#   DataConnector（抽象接口）
#     ├── MySQLConnector     — 基于 pymysql
#     └── PostgreSQLConnector — 基于 psycopg2
#   所有连接器返回 pd.DataFrame，与项目现有数据处理流程无缝衔接

import os
from abc import ABC, abstractmethod
from typing import List, Dict, Optional, Tuple
from contextlib import contextmanager

import pandas as pd
import config


# ============================================================
# 抽象连接器接口
# ============================================================
class DataConnector(ABC):
    """
    数据库连接器抽象基类。
    所有数据库连接器必须实现这些方法。
    """

    @abstractmethod
    def connect(self) -> bool:
        """建立连接，返回是否成功。"""
        ...

    @abstractmethod
    def disconnect(self):
        """断开连接。"""
        ...

    @abstractmethod
    def test_connection(self) -> Tuple[bool, str]:
        """测试连接，返回(是否成功, 信息)。"""
        ...

    @abstractmethod
    def list_databases(self) -> List[str]:
        """列出所有数据库。"""
        ...

    @abstractmethod
    def list_tables(self, database: str = None) -> List[str]:
        """列出指定数据库中的所有表。"""
        ...

    @abstractmethod
    def get_table_schema(self, table: str, database: str = None) -> pd.DataFrame:
        """获取表结构（列名、类型、是否可空等）。"""
        ...

    @abstractmethod
    def query(self, sql: str, params: dict = None) -> pd.DataFrame:
        """执行SQL查询，返回DataFrame。"""
        ...

    @abstractmethod
    def preview_table(self, table: str, limit: int = 10, database: str = None) -> pd.DataFrame:
        """预览表数据（前N行）。"""
        ...

    def get_table_stats(self, table: str, database: str = None) -> Dict:
        """获取表的行数和列数统计。"""
        count_df = self.query(f"SELECT COUNT(*) AS row_count FROM {table}")
        schema = self.get_table_schema(table, database)
        return {
            "table": table,
            "row_count": int(count_df.iloc[0]["row_count"]),
            "column_count": len(schema),
            "columns": schema.to_dict("records"),
        }


# ============================================================
# MySQL 连接器
# ============================================================
class MySQLConnector(DataConnector):
    """
    MySQL 数据库连接器。

    使用方式:
        connector = MySQLConnector(host="localhost", port=3306,
                                   user="root", password="xxx", database="mydb")
        connector.connect()
        df = connector.query("SELECT * FROM sales WHERE amount > 1000")
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 3306,
        user: str = "root",
        password: str = "",
        database: str = "",
        charset: str = "utf8mb4",
    ):
        self.host = host
        self.port = port
        self.user = user
        self.password = password
        self.database = database
        self.charset = charset
        self._conn = None

    def connect(self) -> bool:
        """建立MySQL连接。"""
        try:
            import pymysql
            self._conn = pymysql.connect(
                host=self.host,
                port=self.port,
                user=self.user,
                password=self.password,
                database=self.database or None,
                charset=self.charset,
                connect_timeout=10,
                cursorclass=pymysql.cursors.DictCursor,
            )
            return True
        except Exception as e:
            raise ConnectionError(f"MySQL连接失败: {e}")

    def disconnect(self):
        """关闭连接。"""
        if self._conn and self._conn.open:
            self._conn.close()
            self._conn = None

    def test_connection(self) -> Tuple[bool, str]:
        """测试连接。"""
        try:
            self.connect()
            with self._conn.cursor() as cur:
                cur.execute("SELECT VERSION()")
                version = cur.fetchone()
            self.disconnect()
            return True, f"MySQL {version}"
        except Exception as e:
            return False, str(e)

    def list_databases(self) -> List[str]:
        """列出所有数据库。"""
        df = self.query("SHOW DATABASES")
        return df.iloc[:, 0].tolist()

    def list_tables(self, database: str = None) -> List[str]:
        """列出表。"""
        db = database or self.database
        if not db:
            raise ValueError("请指定数据库名")
        df = self.query(f"SHOW TABLES FROM `{db}`")
        return df.iloc[:, 0].tolist()

    def get_table_schema(self, table: str, database: str = None) -> pd.DataFrame:
        """获取表结构。"""
        db = database or self.database
        return self.query(
            f"SELECT COLUMN_NAME, DATA_TYPE, IS_NULLABLE, COLUMN_KEY, COLUMN_COMMENT "
            f"FROM INFORMATION_SCHEMA.COLUMNS "
            f"WHERE TABLE_SCHEMA = '{db}' AND TABLE_NAME = '{table}' "
            f"ORDER BY ORDINAL_POSITION"
        )

    def query(self, sql: str, params: dict = None) -> pd.DataFrame:
        """执行SQL，返回DataFrame。"""
        if not self._conn or not self._conn.open:
            self.connect()
        try:
            return pd.read_sql(sql, self._conn, params=params)
        except Exception as e:
            # 连接可能断开，重连一次
            self.connect()
            return pd.read_sql(sql, self._conn, params=params)

    def preview_table(self, table: str, limit: int = 10, database: str = None) -> pd.DataFrame:
        """预览表。"""
        db = database or self.database
        full_name = f"`{db}`.`{table}`" if db else f"`{table}`"
        return self.query(f"SELECT * FROM {full_name} LIMIT {limit}")


# ============================================================
# PostgreSQL 连接器
# ============================================================
class PostgreSQLConnector(DataConnector):
    """
    PostgreSQL 数据库连接器。

    使用方式:
        connector = PostgreSQLConnector(host="localhost", port=5432,
                                        user="postgres", password="xxx", database="mydb")
        connector.connect()
        df = connector.query("SELECT * FROM sales")
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 5432,
        user: str = "postgres",
        password: str = "",
        database: str = "",
    ):
        self.host = host
        self.port = port
        self.user = user
        self.password = password
        self.database = database
        self._conn = None

    def connect(self) -> bool:
        try:
            import psycopg2
            self._conn = psycopg2.connect(
                host=self.host,
                port=self.port,
                user=self.user,
                password=self.password,
                dbname=self.database or "postgres",
                connect_timeout=10,
            )
            return True
        except Exception as e:
            raise ConnectionError(f"PostgreSQL连接失败: {e}")

    def disconnect(self):
        if self._conn and not self._conn.closed:
            self._conn.close()
            self._conn = None

    def test_connection(self) -> Tuple[bool, str]:
        try:
            self.connect()
            df = self.query("SELECT version()")
            self.disconnect()
            return True, df.iloc[0, 0]
        except Exception as e:
            return False, str(e)

    def list_databases(self) -> List[str]:
        df = self.query("SELECT datname FROM pg_database WHERE datistemplate = false")
        return df["datname"].tolist()

    def list_tables(self, database: str = None) -> List[str]:
        df = self.query(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'public' AND table_type = 'BASE TABLE'"
        )
        return df["table_name"].tolist()

    def get_table_schema(self, table: str, database: str = None) -> pd.DataFrame:
        return self.query(
            f"SELECT column_name, data_type, is_nullable, column_default "
            f"FROM information_schema.columns "
            f"WHERE table_name = '{table}' AND table_schema = 'public' "
            f"ORDER BY ordinal_position"
        )

    def query(self, sql: str, params: dict = None) -> pd.DataFrame:
        if not self._conn or self._conn.closed:
            self.connect()
        try:
            return pd.read_sql(sql, self._conn, params=params)
        except Exception:
            self.connect()
            return pd.read_sql(sql, self._conn, params=params)

    def preview_table(self, table: str, limit: int = 10, database: str = None) -> pd.DataFrame:
        return self.query(f'SELECT * FROM "{table}" LIMIT {limit}')


# ============================================================
# 连接器工厂
# ============================================================
def create_connector(db_type: str, **kwargs) -> DataConnector:
    """
    数据库连接器工厂函数。

    Args:
        db_type: 数据库类型 ("mysql" 或 "postgresql")
        **kwargs: 连接参数（host, port, user, password, database）

    Returns:
        DataConnector: 对应的连接器实例
    """
    connectors = {
        "mysql": MySQLConnector,
        "postgresql": PostgreSQLConnector,
        "postgres": PostgreSQLConnector,
    }
    cls = connectors.get(db_type.lower())
    if cls is None:
        raise ValueError(f"不支持的数据库类型: {db_type}，支持: {list(connectors.keys())}")
    return cls(**kwargs)


# ============================================================
# Schema 上下文生成（供 LLM 理解数据库结构）
# ============================================================
def generate_db_context(connector: DataConnector, tables: List[str] = None) -> str:
    """
    生成数据库结构的文本摘要，注入到 LLM prompt 中。

    Args:
        connector: 已连接的数据库连接器
        tables: 要包含的表列表，None表示全部

    Returns:
        str: 数据库结构的文本描述
    """
    if tables is None:
        tables = connector.list_tables()

    lines = ["=== 数据库结构 ===\n"]

    for table in tables[:20]:  # 最多20张表，避免token爆炸
        try:
            schema = connector.get_table_schema(table)
            preview = connector.preview_table(table, limit=3)
            stats = connector.get_table_stats(table)

            lines.append(f"表: {table} ({stats['row_count']}行 × {stats['column_count']}列)")
            lines.append("列信息:")
            for _, row in schema.iterrows():
                col_info = f"  - {row.iloc[0]} ({row.iloc[1]})"
                if len(row) > 3 and row.iloc[3]:
                    col_info += f" [{row.iloc[3]}]"
                lines.append(col_info)
            lines.append(f"前3行:\n{preview.to_string()}\n")
        except Exception as e:
            lines.append(f"表 {table}: 读取失败 ({e})\n")

    return "\n".join(lines)
