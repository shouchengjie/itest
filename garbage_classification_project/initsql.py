# initsql.py
"""
初始化数据库角色和管理员账号
修复版本 - 正确处理已存在的账号
"""

from app import app, db, user_datastore
from model import Role, User


def init_roles():
    """初始化角色"""
    print("\n👥 初始化角色...")

    roles_data = [
        ('User', '普通用户'),
        ('Admin', '管理员'),
        ('Root', '超级管理员')
    ]

    created_roles = []
    for role_name, description in roles_data:
        role = Role.query.filter_by(name=role_name).first()
        if not role:
            role = user_datastore.create_role(name=role_name, description=description)
            db.session.add(role)
            created_roles.append(role_name)
            print(f"   ✅ 创建角色: {role_name}")
        else:
            print(f"   ℹ️ 角色已存在: {role_name}")

    if created_roles:
        db.session.commit()
        print(f"   ✅ 已创建角色: {', '.join(created_roles)}")
    else:
        print("   ℹ️ 所有角色都已存在")


def init_admin():
    """初始化管理员账号"""
    print("\n👤 初始化管理员账号...")

    # 查找所有admin账号
    admins = User.query.filter_by(username='admin').all()

    if len(admins) > 1:
        print(f"   ⚠️ 发现 {len(admins)} 个重复的admin账号")
        # 保留第一个，删除其他的
        keep_admin = admins[0]
        for admin in admins[1:]:
            db.session.delete(admin)
        db.session.commit()
        print(f"   ✅ 已清理重复账号，保留 ID: {keep_admin.id}")

    # 查找或创建admin
    admin = User.query.filter_by(username='admin').first()

    if not admin:
        # 创建新管理员
        admin = user_datastore.create_user(
            username='admin',
            password='123456',
            integral=0,
            uncivilized=0,
            blacklist=0,
            active=True
        )
        db.session.add(admin)
        db.session.commit()
        print(f"   ✅ 创建管理员账号成功")
    else:
        print(f"   ℹ️ 管理员账号已存在 (ID: {admin.id})")

        # 确保密码正确
        if admin.password != '123456':
            admin.password = '123456'
            print(f"   ✅ 已重置密码为: 123456")

    # 确保有Root角色
    root_role = Role.query.filter_by(name='Root').first()
    if root_role and root_role not in admin.roles:
        admin.roles.append(root_role)
        db.session.commit()
        print(f"   ✅ 已添加Root角色")

    return admin


def verify_admin():
    """验证管理员账号"""
    admin = User.query.filter_by(username='admin').first()
    if admin:
        print("\n✅ 管理员账号验证:")
        print(f"   - 用户名: {admin.username}")
        print(f"   - 密  码: 123456")
        print(f"   - 用户ID: {admin.id}")
        print(f"   - UUID: {admin.fs_uniquifier}")
        print(f"   - 角色: {[role.name for role in admin.roles]}")
    else:
        print("\n❌ 管理员账号不存在！")


def main():
    print("=" * 60)
    print("🔄 数据库初始化工具")
    print("=" * 60)

    with app.app_context():
        # 初始化角色
        init_roles()

        # 初始化管理员
        admin = init_admin()

        # 验证
        verify_admin()

    print("\n" + "=" * 60)
    print("✨ 数据库初始化完成！")
    print("=" * 60)


if __name__ == '__main__':
    main()