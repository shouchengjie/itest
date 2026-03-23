# errors.py
from flask import render_template, jsonify
from app import app
import logging

logger = logging.getLogger(__name__)


@app.errorhandler(404)
def page_not_found(e):
    """404错误处理 - 页面不存在"""
    logger.warning(f"404错误: {e}")
    return render_template('404.html'), 404


@app.errorhandler(400)
def bad_request(e):
    """400错误处理 - 请求错误"""
    logger.warning(f"400错误: {e}")
    return render_template('400.html', error='您的请求无效，请检查后重试'), 400


@app.errorhandler(500)
def internal_server_error(e):
    """500错误处理 - 服务器内部错误"""
    logger.error(f"500错误: {e}")
    return render_template('500.html'), 500


@app.errorhandler(403)
def forbidden(e):
    """403错误处理 - 权限不足"""
    logger.warning(f"403错误: {e}")
    return render_template('403.html'), 403


@app.errorhandler(405)
def method_not_allowed(e):
    """405错误处理 - 方法不允许"""
    logger.warning(f"405错误: {e}")
    return render_template('405.html'), 405


@app.errorhandler(413)
def request_entity_too_large(e):
    """413错误处理 - 文件过大"""
    logger.warning(f"413错误: 上传文件过大")
    return render_template('413.html', error='上传文件过大，请选择小于10MB的图片'), 413


@app.errorhandler(Exception)
def handle_exception(e):
    """通用错误处理"""
    logger.error(f"未处理的异常: {e}")
    # 如果是API请求，返回JSON格式
    if request and request.path and request.path.startswith('/api'):
        return jsonify({'error': '服务器内部错误'}), 500
    return render_template('500.html'), 500