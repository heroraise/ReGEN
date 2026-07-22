
import datetime
import os


def ensure_dir(dir_path):

    os.makedirs(dir_path, exist_ok=True)

def set_color(log, color, highlight=True):
    color_set = ["black", "red", "green", "yellow", "blue", "pink", "cyan", "white"]
    try:
        index = color_set.index(color)
    except:
        index = len(color_set) - 1
    prev_log = "\033["
    if highlight:
        prev_log += "1;3"
    else:
        prev_log += "0;3"
    prev_log += str(index) + "m"
    return prev_log + log + "\033[0m"

def get_local_time():
    r"""Get current time

    Returns:
        str: current time
    """
    cur = datetime.datetime.now()
    cur = cur.strftime("%b-%d-%Y_%H-%M-%S")

    return cur


def get_checkpoint_dir_name(data_path):
    """
    生成包含embedding信息和时间戳的checkpoint文件夹名称

    Args:
        data_path (str): 原始embedding文件的路径

    Returns:
        str: 格式为 "timestamp_embedding_name" 的文件夹名称
    """
    # 获取embedding文件的相对路径和名称
    # 提取文件名（不含路径）
    emb_filename = os.path.basename(data_path)
    # 移除文件扩展名
    emb_name = os.path.splitext(emb_filename)[0]

    # 获取时间戳
    timestamp = get_local_time()

    # 组合成checkpoint文件夹名称
    ckpt_dir_name = "{}_{}".format(timestamp, emb_name)

    return ckpt_dir_name


def get_embedding_info(data_path):
    """
    提取embedding文件的详细信息

    Args:
        data_path (str): 原始embedding文件的路径

    Returns:
        dict: 包含embedding文件信息的字典
    """
    info = {
        "absolute_path": os.path.abspath(data_path),
        "relative_path": data_path,
        "filename": os.path.basename(data_path),
        "directory": os.path.dirname(data_path),
        "file_size_bytes": os.path.getsize(data_path) if os.path.exists(data_path) else None,
    }
    return info



