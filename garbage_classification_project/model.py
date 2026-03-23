# model.py
from extensions import db
from flask_security import RoleMixin, UserMixin
import uuid

# 用户-角色关联表 - 只定义一次
roles_users = db.Table('roles_users',
    db.Column('user_id', db.Integer(), db.ForeignKey('user.id')),
    db.Column('role_id', db.Integer(), db.ForeignKey('role.id'))
)


class Role(db.Model, RoleMixin):
    """角色模型"""
    __tablename__ = 'role'

    id = db.Column(db.Integer(), primary_key=True)
    name = db.Column(db.String(80), unique=True)
    description = db.Column(db.String(255))

    def __repr__(self):
        return f'<Role {self.name}>'


class User(db.Model, UserMixin):
    """用户模型"""
    __tablename__ = 'user'

    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(128), nullable=False, unique=True)
    password = db.Column(db.String(128), nullable=False)
    integral = db.Column(db.Integer, nullable=False, default=0)
    uncivilized = db.Column(db.Integer, nullable=False, default=0)
    blacklist = db.Column(db.Integer, nullable=False, default=0)
    active = db.Column(db.Boolean(), default=True)

    # flask-security 4.0+ 必需字段 - 这个是UUID字符串，不是ID
    fs_uniquifier = db.Column(db.String(64), unique=True, nullable=False,
                              default=lambda: str(uuid.uuid4()))

    # 关系
    roles = db.relationship('Role', secondary=roles_users,
                            backref=db.backref('users', lazy='dynamic'))

    def get_id(self):
        """重写get_id方法，返回字符串类型的ID"""
        return str(self.id)

    def __repr__(self):
        return f'<User {self.username}>'


# model.py - Trash
class Trash(db.Model):
    """垃圾投放记录 - 6类垃圾"""
    __tablename__ = 'trash'

    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(128), nullable=False)
    community = db.Column(db.String(128), nullable=False)

    # 6类垃圾投放数量
    biodegradable = db.Column(db.Integer, nullable=False, default=0)  # 可降解
    cardboard = db.Column(db.Integer, nullable=False, default=0)  # 纸板
    glass = db.Column(db.Integer, nullable=False, default=0)  # 玻璃
    metal = db.Column(db.Integer, nullable=False, default=0)  # 金属
    paper = db.Column(db.Integer, nullable=False, default=0)  # 纸张
    plastic = db.Column(db.Integer, nullable=False, default=0)  # 塑料

    time = db.Column(db.DateTime, nullable=False)


class Commodity(db.Model):
    """积分商城商品"""
    __tablename__ = 'commodity'

    id = db.Column(db.Integer, primary_key=True)
    commodity = db.Column(db.String(128), nullable=False)
    number = db.Column(db.Integer, nullable=False)
    integral = db.Column(db.Integer, nullable=False, default=1000)


class Popular_science(db.Model):
    """垃圾分类科普"""
    __tablename__ = 'popular_science'

    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(128), nullable=False)
    classification = db.Column(db.String(128), nullable=False)
    name = db.Column(db.String(128), nullable=False)
    introduction = db.Column(db.Text)


class Recycling(db.Model):
    """旧物回收"""
    __tablename__ = 'recycling'

    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(128), nullable=False)
    name = db.Column(db.String(128), nullable=False)
    classification = db.Column(db.String(128), nullable=False)
    image_path = db.Column(db.String(128), nullable=False)
    pickup_code = db.Column(db.Integer, nullable=False)
    recycling = db.Column(db.Integer, nullable=False, default=0)

class Community(db.Model):
    """社区垃圾容量 - 6类垃圾"""
    __tablename__ = 'community'

    id = db.Column(db.Integer, primary_key=True)
    community = db.Column(db.String(128), nullable=False)

    # 6类垃圾当前使用量
    biodegradable_trash = db.Column(db.Integer, nullable=False, default=0)  # 可降解
    cardboard_trash = db.Column(db.Integer, nullable=False, default=0)  # 纸板
    glass_trash = db.Column(db.Integer, nullable=False, default=0)  # 玻璃
    metal_trash = db.Column(db.Integer, nullable=False, default=0)  # 金属
    paper_trash = db.Column(db.Integer, nullable=False, default=0)  # 纸张
    plastic_trash = db.Column(db.Integer, nullable=False, default=0)  # 塑料

    # 6类垃圾原始容量
    biodegradable_original = db.Column(db.Integer, nullable=False, default=0)
    cardboard_original = db.Column(db.Integer, nullable=False, default=0)
    glass_original = db.Column(db.Integer, nullable=False, default=0)
    metal_original = db.Column(db.Integer, nullable=False, default=0)
    paper_original = db.Column(db.Integer, nullable=False, default=0)
    plastic_original = db.Column(db.Integer, nullable=False, default=0)


class Linshi(db.Model):
    """临时识别结果"""
    __tablename__ = 'linshi'

    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(128), nullable=False)
    image_path = db.Column(db.String(128), nullable=False)
    cls = db.Column(db.Text, nullable=False)
    cls_number = db.Column(db.String(128), nullable=False)
    cls_4 = db.Column(db.String(128), nullable=True, default='')
    cls_4_counts = db.Column(db.String(128), nullable=True, default='')