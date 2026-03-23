from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
from flask_security import SQLAlchemyUserDatastore, current_user
from flask_login import login_user, logout_user, login_required
from extensions import db, login_manager
from model import User, Role, Trash, Commodity, Popular_science, Recycling, Community, Linshi
from shibie import get_detection
import os
from werkzeug.utils import secure_filename
from datetime import datetime
import random
import sys
import socket
import json

# 初始化应用
app = Flask(__name__)

# ==================== 配置部分 ====================
app.config['SECRET_KEY'] = 'dev'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///garbage.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = 'static/image/up'
app.config['OUTPUT_FOLDER'] = 'static/image/out'
app.config['RECYCLING_FOLDER'] = 'static/image/recycling'
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg', 'gif'}
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024  # 限制上传文件大小为10MB

# ==================== 初始化扩展 ====================
db.init_app(app)
login_manager.init_app(app)
login_manager.login_view = 'login'
login_manager.login_message = '请先登录'


@login_manager.user_loader
def load_user(user_id):
    """加载用户的回调函数"""
    try:
        return User.query.get(int(user_id))
    except (ValueError, TypeError):
        return User.query.filter_by(fs_uniquifier=user_id).first()


# 创建 user_datastore
user_datastore = SQLAlchemyUserDatastore(db, User, Role)


# ==================== 上下文处理器 ====================
@app.context_processor
def inject_now():
    """注入当前时间到模板"""
    from datetime import datetime
    return {'now': datetime.now()}


# ==================== 辅助函数 ====================
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']


def ensure_dirs():
    """确保上传目录存在"""
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)
    os.makedirs(app.config['RECYCLING_FOLDER'], exist_ok=True)


# ==================== 首页 ====================
@app.route('/')
def index():
    """首页 - 公开访问"""
    return render_template('index.html')


# ==================== 登录 ====================
@app.route('/login', methods=['GET', 'POST'])
def login():
    """登录页面"""
    if current_user.is_authenticated:
        return redirect(url_for('index'))

    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')

        user = User.query.filter_by(username=username).first()

        if user and user.password == password:
            if user.blacklist == 1:
                flash('账号已被拉黑，请联系管理员', 'danger')
                return render_template('login.html')

            login_user(user)
            flash('登录成功', 'success')
            return redirect(url_for('index'))
        else:
            flash('用户名或密码错误', 'danger')

    return render_template('login.html')


# ==================== 注册 ====================
@app.route('/logging', methods=['GET', 'POST'])
def logging():
    """注册页面"""
    if current_user.is_authenticated:
        return redirect(url_for('index'))

    if request.method == 'POST':
        username = request.form.get('username')
        password1 = request.form.get('password1')
        password2 = request.form.get('password2')

        if password1 != password2:
            flash('两次密码不一致', 'danger')
            return render_template('logging.html')

        if User.query.filter_by(username=username).first():
            flash('用户名已存在', 'danger')
            return render_template('logging.html')

        user = User(
            username=username,
            password=password1,
            integral=0,
            uncivilized=0,
            blacklist=0
        )
        db.session.add(user)
        db.session.commit()

        user_role = Role.query.filter_by(name='User').first()
        if user_role:
            user.roles.append(user_role)
            db.session.commit()

        flash('注册成功，请登录', 'success')
        return redirect(url_for('login'))

    return render_template('logging.html')


# ==================== 登出 ====================
@app.route('/logout')
@login_required
def logout():
    """用户登出"""
    logout_user()
    flash('已退出登录', 'success')
    return redirect(url_for('index'))


# ==================== 垃圾识别 ====================
@app.route('/Trash_detect', methods=['GET', 'POST'])
@login_required
def Trash_detect():
    """垃圾识别页面 - YOLOv11 6类识别"""
    if request.method == 'POST':
        if 'file' not in request.files:
            return jsonify({'error': '没有文件'}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': '没有选择文件'}), 400

        if file and allowed_file(file.filename):
            ensure_dirs()
            filename = secure_filename(file.filename)
            name, ext = os.path.splitext(filename)
            filename = f"{name}_{datetime.now().strftime('%Y%m%d%H%M%S')}{ext}"
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            try:
                # 检查YOLOv11模型文件是否存在
                if not os.path.exists('static/weight/best.pt'):
                    return jsonify({'error': 'YOLOv11模型文件不存在'}), 500

                # 调用YOLOv11识别 - 返回6类结果
                result_path, cls_names, cls_num = get_detection(filename)

                # 保存临时结果
                linshi = Linshi(
                    username=current_user.username,
                    image_path=result_path,
                    cls=','.join(cls_names),
                    cls_number=','.join(map(str, cls_num)),
                    cls_4='',           # 不再使用四大分类
                    cls_4_counts=''     # 不再使用四大分类
                )
                db.session.add(linshi)
                db.session.commit()

                # 返回JSON响应
                return jsonify({
                    'success': True,
                    'linshi_id': linshi.id,
                    'redirect': url_for('detect_result', linshi_id=linshi.id),
                    'image_path': result_path,
                    'cls_names': cls_names,
                    'cls_num': cls_num
                })
            except Exception as e:
                print(f"识别错误: {str(e)}")
                return jsonify({'error': str(e)}), 500

    return render_template('Trash_detect.html')


# ==================== 识别结果页面 ====================
@app.route('/detect_result')
@login_required
def detect_result():
    """显示识别结果"""
    linshi_id = request.args.get('linshi_id')
    if not linshi_id:
        flash('没有识别结果', 'danger')
        return redirect(url_for('Trash_detect'))

    try:
        linshi = Linshi.query.get(int(linshi_id))
        if not linshi:
            flash('识别结果不存在', 'danger')
            return redirect(url_for('Trash_detect'))

        # 解析6类结果
        cls_names = linshi.cls.split(',') if linshi.cls else []
        cls_num = list(map(int, linshi.cls_number.split(','))) if linshi.cls_number else []

        return render_template('detect_result.html',
                               image_path=linshi.image_path,
                               cls=cls_names,
                               cls_num=cls_num,
                               linshi_id=linshi.id)
    except Exception as e:
        print(f"获取结果错误: {str(e)}")
        flash('获取识别结果失败', 'danger')
        return redirect(url_for('Trash_detect'))


# ==================== 垃圾投放 ====================
@app.route('/disposal_trash', methods=['GET', 'POST'])
@login_required
def disposal_trash():
    """垃圾投放页面"""
    if request.method == 'POST':
        linshi_id = request.form.get('linshi_id')
        community_id = request.form.get('community')

        if not linshi_id:
            flash('识别结果ID不存在', 'danger')
            return redirect(url_for('Trash_detect'))

        linshi = Linshi.query.get(linshi_id)
        if not linshi:
            flash('识别结果不存在', 'danger')
            return redirect(url_for('Trash_detect'))

        community = Community.query.get(community_id)
        if not community:
            flash('社区不存在', 'danger')
            return redirect(url_for('Trash_detect'))

        # 解析6类结果（不再有四大分类）
        cls_names = linshi.cls.split(',') if linshi.cls else []
        cls_num = list(map(int, linshi.cls_number.split(','))) if linshi.cls_number else []

        # 计算总投放数量
        total_items = sum(cls_num)

        if total_items == 0:
            flash('没有可投放的垃圾', 'warning')
            return redirect(url_for('Trash_detect'))

        # 检查容量（简化版：检查总容量）
        current_total = (community.recyclable_trash + community.non_recyclable_trash +
                         community.hazardous_trash + community.kitchen_trash)
        total_original = (community.recyclable_trash_original + community.non_recyclable_trash_original +
                          community.hazardous_trash_original + community.kitchen_trash_original)

        if current_total + total_items > total_original:
            flash(f'社区【{community.community}】容量不足', 'danger')
            return redirect(url_for('disposal_trash', linshi_id=linshi_id))

        # 检查混投行为（投放多种垃圾视为混投）
        if len(cls_names) > 1:
            current_user.uncivilized += 1
            flash('检测到垃圾混投，已记录不文明行为', 'warning')

        # 简化版：将所有垃圾投放到不可回收桶
        community.non_recyclable_trash += total_items

        # 记录投放历史
        trash = Trash(
            username=current_user.username,
            community=community.community,
            recyclable_trash=0,
            non_recyclable_trash=total_items,
            hazardous_trash=0,
            kitchen_trash=0,
            time=datetime.now()
        )
        db.session.add(trash)

        # 增加积分
        points = total_items * 10
        current_user.integral += points

        db.session.commit()

        flash(f'投放成功！+{points}积分', 'success')
        return redirect(url_for('Trash_disposal', page=1))

    # GET请求
    linshi_id = request.args.get('linshi_id')
    communities = Community.query.all()

    cls_names = []
    cls_num = []
    image_path = ''

    if linshi_id:
        linshi = Linshi.query.get(linshi_id)
        if linshi:
            cls_names = linshi.cls.split(',') if linshi.cls else []
            cls_num = list(map(int, linshi.cls_number.split(','))) if linshi.cls_number else []
            image_path = linshi.image_path
        else:
            flash('识别结果不存在', 'danger')
            return redirect(url_for('Trash_detect'))

    return render_template('disposal.html',
                           communities=communities,
                           image_path=image_path,
                           cls_names=cls_names,
                           cls_num=cls_num,
                           linshi_id=linshi_id)


@app.route('/Trash_disposal/<int:page>')
@login_required
def Trash_disposal(page):
    """投放记录列表"""
    per_page = 10
    paginate = Trash.query.filter_by(username=current_user.username) \
        .order_by(Trash.time.desc()) \
        .paginate(page=page, per_page=per_page, error_out=False)

    return render_template('Trash_disposal.html',
                           trashs=paginate.items,
                           paginate=paginate)


# ==================== 积分商城 ====================
@app.route('/commodity')
@login_required
def commodity():
    """积分商城"""
    commodities = Commodity.query.all()
    return render_template('commodity.html', commodities=commodities, user=current_user)


@app.route('/commodity_add', methods=['GET', 'POST'])
@login_required
def commodity_add():
    """添加商品"""
    if not (current_user.has_role('Admin') or current_user.has_role('Root')):
        flash('无权访问', 'danger')
        return redirect(url_for('commodity'))

    if request.method == 'POST':
        commodity = Commodity(
            commodity=request.form.get('commodity'),
            number=int(request.form.get('number')),
            integral=int(request.form.get('integral'))
        )
        db.session.add(commodity)
        db.session.commit()
        flash('商品添加成功', 'success')
        return redirect(url_for('commodity'))

    return render_template('commodity_add.html')


@app.route('/commodity_change/<int:id>', methods=['GET', 'POST'])
@login_required
def commodity_change(id):
    """修改商品"""
    if not (current_user.has_role('Admin') or current_user.has_role('Root')):
        flash('无权访问', 'danger')
        return redirect(url_for('commodity'))

    commodity = Commodity.query.get_or_404(id)

    if request.method == 'POST':
        commodity.number = int(request.form.get('number'))
        commodity.integral = int(request.form.get('integral'))
        db.session.commit()
        flash('商品修改成功', 'success')
        return redirect(url_for('commodity'))

    return render_template('commodity_change.html', commodity=commodity)


@app.route('/commodity_del/<int:id>', methods=['POST'])
@login_required
def commodity_del(id):
    """删除商品"""
    if not (current_user.has_role('Admin') or current_user.has_role('Root')):
        flash('无权访问', 'danger')
        return redirect(url_for('commodity'))

    commodity = Commodity.query.get_or_404(id)
    db.session.delete(commodity)
    db.session.commit()
    flash('商品删除成功', 'success')
    return redirect(url_for('commodity'))


@app.route('/commodity_duihuan', methods=['POST'])
@login_required
def commodity_duihuan():
    """兑换商品"""
    try:
        data = request.get_json()
        commodity_id = data.get('id')
        quantity = data.get('quantity')

        commodity = Commodity.query.get(commodity_id)
        if not commodity:
            return jsonify({'error': '商品不存在'}), 404

        total_integral = commodity.integral * quantity

        if current_user.integral < total_integral:
            return jsonify({'error': '积分不足'}), 400

        if commodity.number < quantity:
            return jsonify({'error': '库存不足'}), 400

        current_user.integral -= total_integral
        commodity.number -= quantity
        db.session.commit()

        return jsonify({
            'success': True,
            'new_commodity_number': commodity.number,
            'user_integral': current_user.integral
        })
    except Exception as e:
        print(f"兑换出错: {e}")
        return jsonify({'error': '服务器错误'}), 500


# ==================== 垃圾科普 ====================
@app.route('/popular_science')
@login_required
def popular_science():
    """科普列表"""
    sciences = Popular_science.query.all()
    return render_template('popular_science.html', popular_sciences=sciences)


@app.route('/popular_science_add', methods=['GET', 'POST'])
@login_required
def popular_science_add():
    """添加科普"""
    if not (current_user.has_role('Admin') or current_user.has_role('Root')):
        flash('无权访问', 'danger')
        return redirect(url_for('popular_science'))

    if request.method == 'POST':
        science = Popular_science(
            username=current_user.username,
            classification=request.form.get('classification'),
            name=request.form.get('name'),
            introduction=request.form.get('introduction')
        )
        db.session.add(science)
        db.session.commit()
        flash('科普添加成功', 'success')
        return redirect(url_for('popular_science'))

    return render_template('popular_science_add.html')


@app.route('/popular_science_instance/<int:id>')
@login_required
def popular_science_instance(id):
    """科普详情"""
    science = Popular_science.query.get_or_404(id)
    return render_template('popular_science_instance.html', popular_science=science)


@app.route('/popular_science_change/<int:id>', methods=['GET', 'POST'])
@login_required
def popular_science_change(id):
    """修改科普"""
    if not (current_user.has_role('Admin') or current_user.has_role('Root')):
        flash('无权访问', 'danger')
        return redirect(url_for('popular_science'))

    science = Popular_science.query.get_or_404(id)

    if request.method == 'POST':
        science.classification = request.form.get('classification')
        science.name = request.form.get('name')
        science.introduction = request.form.get('introduction')
        db.session.commit()
        flash('科普修改成功', 'success')
        return redirect(url_for('popular_science'))

    return render_template('popular_science_change.html', popular_science=science)


@app.route('/popular_science_del/<int:id>', methods=['POST'])
@login_required
def popular_science_del(id):
    """删除科普"""
    if not (current_user.has_role('Admin') or current_user.has_role('Root')):
        flash('无权访问', 'danger')
        return redirect(url_for('popular_science'))

    science = Popular_science.query.get_or_404(id)
    db.session.delete(science)
    db.session.commit()
    flash('科普删除成功', 'success')
    return redirect(url_for('popular_science'))


# ==================== 旧物回收 ====================
@app.route('/recycling')
@login_required
def recycling():
    """旧物回收列表"""
    if current_user.has_role('Root') or current_user.has_role('Admin'):
        items = Recycling.query.all()
    else:
        items = Recycling.query.filter_by(username=current_user.username).all()
    return render_template('recycling.html', recyclings=items)


@app.route('/recycling_add', methods=['GET', 'POST'])
@login_required
def recycling_add():
    """添加旧物"""
    if request.method == 'POST':
        name = request.form.get('name')
        classification = request.form.get('classification')

        if 'file' in request.files:
            file = request.files['file']
            if file and allowed_file(file.filename):
                ensure_dirs()
                filename = secure_filename(file.filename)
                name_part, ext = os.path.splitext(filename)
                filename = f"{name_part}_{datetime.now().strftime('%Y%m%d%H%M%S')}{ext}"
                filepath = os.path.join(app.config['RECYCLING_FOLDER'], filename)
                file.save(filepath)

                pickup_code = random.randint(100000, 999999)

                recycling = Recycling(
                    username=current_user.username,
                    name=name,
                    classification=classification,
                    image_path=filename,
                    pickup_code=pickup_code,
                    recycling=0
                )
                db.session.add(recycling)
                db.session.commit()

                return jsonify({'success': True, 'redirect': url_for('recycling')})

        return jsonify({'success': False, 'error': '文件上传失败'}), 400

    return render_template('recycling_add.html')


@app.route('/recycling_del/<int:id>', methods=['POST'])
@login_required
def recycling_del(id):
    """删除旧物"""
    item = Recycling.query.get_or_404(id)

    if item.username != current_user.username and not current_user.has_role('Root'):
        flash('无权删除', 'danger')
        return redirect(url_for('recycling'))

    db.session.delete(item)
    db.session.commit()
    flash('删除成功', 'success')
    return redirect(url_for('recycling'))


@app.route('/recycling_huishou', methods=['POST'])
@login_required
def recycling_huishou():
    """回收旧物"""
    if not (current_user.has_role('Admin') or current_user.has_role('Root')):
        return jsonify({'error': '无权操作'}), 403

    data = request.get_json()
    item_id = data.get('id')
    code = data.get('quantity')

    item = Recycling.query.get(item_id)
    if not item:
        return jsonify({'error': '记录不存在'}), 404

    if item.recycling == 1:
        return jsonify({'error': '已被回收'}), 400

    if str(item.pickup_code) != str(code):
        return jsonify({'error': '验证码错误'}), 400

    item.recycling = 1
    db.session.commit()

    return jsonify({'success': True})


# ==================== 社区管理 ====================
@app.route('/community')
@login_required
def community():
    """社区列表"""
    communities = Community.query.all()
    return render_template('community.html', communities=communities)


@app.route('/community_add', methods=['GET', 'POST'])
@login_required
def community_add():
    """添加社区"""
    if not (current_user.has_role('Admin') or current_user.has_role('Root')):
        flash('无权访问', 'danger')
        return redirect(url_for('community'))

    if request.method == 'POST':
        community = Community(
            community=request.form.get('community'),
            recyclable_trash_original=int(request.form.get('recyclable_trash')),
            non_recyclable_trash_original=int(request.form.get('non_recyclable_trash')),
            hazardous_trash_original=int(request.form.get('hazardous_trash')),
            kitchen_trash_original=int(request.form.get('kitchen_trash')),
            recyclable_trash=int(request.form.get('recyclable_trash')),
            non_recyclable_trash=int(request.form.get('non_recyclable_trash')),
            hazardous_trash=int(request.form.get('hazardous_trash')),
            kitchen_trash=int(request.form.get('kitchen_trash'))
        )
        db.session.add(community)
        db.session.commit()
        flash('社区添加成功', 'success')
        return redirect(url_for('community'))

    return render_template('community_add.html')


@app.route('/community_change/<int:id>', methods=['GET', 'POST'])
@login_required
def community_change(id):
    """修改社区"""
    if not (current_user.has_role('Admin') or current_user.has_role('Root')):
        flash('无权访问', 'danger')
        return redirect(url_for('community'))

    community = Community.query.get_or_404(id)

    if request.method == 'POST':
        community.recyclable_trash_original = int(request.form.get('recyclable_trash'))
        community.non_recyclable_trash_original = int(request.form.get('non_recyclable_trash'))
        community.hazardous_trash_original = int(request.form.get('hazardous_trash'))
        community.kitchen_trash_original = int(request.form.get('kitchen_trash'))
        community.recyclable_trash = int(request.form.get('recyclable_trash'))
        community.non_recyclable_trash = int(request.form.get('non_recyclable_trash'))
        community.hazardous_trash = int(request.form.get('hazardous_trash'))
        community.kitchen_trash = int(request.form.get('kitchen_trash'))
        db.session.commit()
        flash('社区修改成功', 'success')
        return redirect(url_for('community'))

    return render_template('community_change.html', community=community)


@app.route('/community_recover/<int:id>', methods=['POST'])
@login_required
def community_recover(id):
    """回收社区垃圾"""
    if not (current_user.has_role('Admin') or current_user.has_role('Root')):
        flash('无权操作', 'danger')
        return redirect(url_for('community'))

    community = Community.query.get_or_404(id)

    total_recycled = community.recyclable_trash + community.non_recyclable_trash + community.hazardous_trash + community.kitchen_trash

    community.recyclable_trash = 0
    community.non_recyclable_trash = 0
    community.hazardous_trash = 0
    community.kitchen_trash = 0

    db.session.commit()

    flash(f'社区【{community.community}】垃圾已全部回收清零！共回收 {total_recycled} 件垃圾', 'success')
    return redirect(url_for('community'))


@app.route('/community/rename/<int:id>', methods=['POST'])
@login_required
def community_rename(id):
    """修改社区名称"""
    if not (current_user.has_role('Admin') or current_user.has_role('Root')):
        return jsonify({'error': '无权操作'}), 403

    data = request.get_json()
    new_name = data.get('name', '').strip()

    if not new_name or len(new_name) < 2 or len(new_name) > 50:
        return jsonify({'error': '社区名称长度必须在2-50个字符之间'}), 400

    existing = Community.query.filter_by(community=new_name).first()
    if existing and existing.id != id:
        return jsonify({'error': '社区名称已存在'}), 400

    community = Community.query.get_or_404(id)
    old_name = community.community
    community.community = new_name

    Trash.query.filter_by(community=old_name).update({'community': new_name})

    db.session.commit()

    return jsonify({'success': True})


@app.route('/community_delete/<int:id>', methods=['POST'])
@login_required
def community_delete(id):
    """删除社区"""
    if not (current_user.has_role('Admin') or current_user.has_role('Root')):
        flash('无权操作', 'danger')
        return redirect(url_for('community'))

    community = Community.query.get_or_404(id)
    community_name = community.community

    db.session.delete(community)
    db.session.commit()

    flash(f'社区【{community_name}】已成功删除', 'success')
    return redirect(url_for('community'))


# ==================== 调试路由 ====================
@app.route('/debug/users')
@login_required
def debug_users():
    """调试：查看所有用户"""
    if not current_user.has_role('Root'):
        return "只有Root可访问"

    users = User.query.all()
    result = "<h2>所有用户列表</h2>"
    result += "<table border='1' cellpadding='10'>"
    result += "<tr><th>ID</th><th>用户名</th><th>角色</th><th>积分</th><th>黑名单</th></tr>"

    for user in users:
        roles = ', '.join([role.name for role in user.roles])
        result += f"<tr>"
        result += f"<td>{user.id}</td>"
        result += f"<td>{user.username}</td>"
        result += f"<td>{roles}</td>"
        result += f"<td>{user.integral}</td>"
        result += f"<td>{user.blacklist}</td>"
        result += f"</tr>"

    result += "</table>"
    return result


# ==================== 权限管理 ====================
@app.route('/user_role')
@login_required
def user_role():
    """用户权限管理"""
    if not current_user.has_role('Root'):
        flash('无权访问', 'danger')
        return redirect(url_for('index'))

    users = User.query.all()
    return render_template('user_role.html', users=users)


@app.route('/promote_role/<username>')
@login_required
def promote_role(username):
    """提升权限 - 将User提升为Admin"""
    if not current_user.has_role('Root'):
        flash('无权操作', 'danger')
        return redirect(url_for('user_role'))

    user = User.query.filter_by(username=username).first()
    if not user:
        flash('用户不存在', 'danger')
        return redirect(url_for('user_role'))

    admin_role = Role.query.filter_by(name='Admin').first()
    user_role = Role.query.filter_by(name='User').first()

    if not admin_role or not user_role:
        flash('角色不存在，请先运行 initsql.py 初始化数据库', 'danger')
        return redirect(url_for('user_role'))

    user.roles = []
    user.roles.append(admin_role)

    try:
        db.session.commit()
        flash(f'用户 {username} 已成功提升为审核员', 'success')
    except Exception as e:
        db.session.rollback()
        flash(f'操作失败: {str(e)}', 'danger')

    return redirect(url_for('user_role'))


@app.route('/reduce_role/<username>')
@login_required
def reduce_role(username):
    """降低权限 - 将Admin降为User"""
    if not current_user.has_role('Root'):
        flash('无权操作', 'danger')
        return redirect(url_for('user_role'))

    user = User.query.filter_by(username=username).first()
    if not user:
        flash('用户不存在', 'danger')
        return redirect(url_for('user_role'))

    admin_role = Role.query.filter_by(name='Admin').first()
    user_role = Role.query.filter_by(name='User').first()

    if not admin_role or not user_role:
        flash('角色不存在，请先运行 initsql.py 初始化数据库', 'danger')
        return redirect(url_for('user_role'))

    user.roles = []
    user.roles.append(user_role)

    try:
        db.session.commit()
        flash(f'用户 {username} 已成功降为普通用户', 'success')
    except Exception as e:
        db.session.rollback()
        flash(f'操作失败: {str(e)}', 'danger')

    return redirect(url_for('user_role'))


# ==================== 不文明管理 ====================
@app.route('/blacklist')
@login_required
def blacklist():
    """不文明管理"""
    if not current_user.has_role('Root'):
        flash('无权访问', 'danger')
        return redirect(url_for('index'))

    users = User.query.all()
    return render_template('blacklist.html', users=users)


@app.route('/blacklist_user/<int:id>')
@login_required
def blacklist_user(id):
    """拉黑用户"""
    if not current_user.has_role('Root'):
        flash('无权操作', 'danger')
        return redirect(url_for('blacklist'))

    user = User.query.get_or_404(id)
    user.blacklist = 1
    db.session.commit()
    flash(f'已拉黑用户 {user.username}', 'success')
    return redirect(url_for('blacklist'))


@app.route('/recover_user/<int:id>')
@login_required
def recover_user(id):
    """恢复用户"""
    if not current_user.has_role('Root'):
        flash('无权操作', 'danger')
        return redirect(url_for('blacklist'))

    user = User.query.get_or_404(id)
    user.blacklist = 0
    db.session.commit()
    flash(f'已恢复用户 {user.username}', 'success')
    return redirect(url_for('blacklist'))


# ==================== 错误处理 ====================
@app.errorhandler(404)
def page_not_found(e):
    return render_template('404.html'), 404


@app.errorhandler(400)
def bad_request(e):
    return render_template('400.html'), 400


@app.errorhandler(500)
def internal_server_error(e):
    return render_template('500.html'), 500


# ==================== 启动 ====================
if __name__ == '__main__':
    with app.app_context():
        # 创建所有表
        db.create_all()
        print("✅ 数据库表创建完成")

        # 检查并创建必要的目录
        ensure_dirs()
        print("✅ 目录检查完成")

        # 检查管理员账号
        if not User.query.filter_by(username='admin').first():
            print("\n⚠️  未检测到管理员账号，请运行以下命令初始化：")
            print("   python initsql.py")
            print("\n   或者直接运行 initsql.py 初始化管理员账号\n")
        else:
            admin = User.query.filter_by(username='admin').first()
            print("✅ 管理员账号已存在")
            print(f"   - 用户名: admin")
            print(f"   - 密  码: 123456")
            print(f"   - 用户ID: {admin.id}")

        # 检查YOLOv11模型文件
        if not os.path.exists('static/weight/best.pt'):
            print("⚠️  警告：YOLOv11模型文件不存在 (static/weight/best.pt)")
            print("   请将训练好的 best.pt 模型文件复制到 static/weight/ 目录")
        else:
            print("✅ YOLOv11模型文件已就绪")

    # 启动应用
    print("\n🚀 启动服务器...")
    print("📌 本地访问: http://127.0.0.1:5000")

    try:
        hostname = socket.gethostname()
        local_ip = socket.gethostbyname(hostname)
        print(f"📌 局域网访问: http://{local_ip}:5000")
    except:
        print("📌 局域网访问: 请查看本机IP地址")

    print("📌 按 Ctrl+C 停止服务器\n")

    app.run(debug=True, host='0.0.0.0', port=5000)