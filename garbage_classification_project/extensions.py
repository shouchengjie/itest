# extensions.py
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager

# 创建扩展实例但不初始化
db = SQLAlchemy()
login_manager = LoginManager()