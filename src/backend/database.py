import os
import bcrypt
from datetime import datetime
from sqlalchemy import create_engine, Column, String, Integer, Boolean, DateTime, Index, event
from sqlalchemy.orm import sessionmaker, declarative_base

# --- 路徑邏輯 ---
DB_URL = os.getenv("DATABASE_URL", "sqlite:///./data/housekeeper-bee-vision.db")

if DB_URL.startswith("sqlite:///"):
    db_file_path = DB_URL[len("sqlite:///"):]
    db_dir = os.path.dirname(db_file_path)
    if db_dir:
        os.makedirs(db_dir, exist_ok=True)

engine = create_engine(
    DB_URL,
    connect_args={"check_same_thread": False, "timeout": 30}
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

@event.listens_for(engine, "connect")
def set_sqlite_pragma(dbapi_connection, connection_record):
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA synchronous=NORMAL")
    cursor.close()

# --- 資料表定義 ---
class APIKey(Base):
    __tablename__ = "api_keys"
    api_key = Column(String, primary_key=True, index=True)
    is_active = Column(Boolean, default=True)
    family_code = Column(String)
    quote = Column(Integer, default=1000)
    usage = Column(Integer, default=0)
    effective_dt = Column(DateTime, default=datetime.now)
    expired_dt = Column(DateTime)
    __table_args__ = (
        Index('idx_family_active', 'family_code', 'is_active'),
    )

class Job(Base):
    __tablename__ = "jobs"
    job_uid = Column(String, primary_key=True)
    job_name = Column(String)
    family_code = Column(String, index=True)
    status = Column(String)
    num_of_obj_detect = Column(Integer, default=0)
    start_dt = Column(DateTime, default=datetime.now)
    end_dt = Column(DateTime)

class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, unique=True, index=True)
    password = Column(String)
    role = Column(String, default="admin")
    created_at = Column(DateTime, default=datetime.now)


# --- 密碼工具 — 直接使用 bcrypt，移除 passlib ---
def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")

# Alias for any legacy callers
get_password_hash = hash_password

def verify_password(plain_password: str, hashed_password: str) -> bool:
    return bcrypt.checkpw(
        plain_password.encode("utf-8"),
        hashed_password.encode("utf-8")
    )

# --- 初始化資料庫 ---
def init_db():
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        admin_exists = db.query(User).filter(User.username == "admin").first()
        if not admin_exists:
            hashed_pwd = hash_password("pwd")
            default_admin = User(
                username="admin",
                password=hashed_pwd,
                role="superuser"
            )
            db.add(default_admin)
            db.commit()
            print("超級用戶 admin 建立成功！(已加密儲存)")
    finally:
        db.close()

if __name__ == "__main__":
    init_db()
