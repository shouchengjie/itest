# src/data_analysis.py
import os
import yaml
import matplotlib.pyplot as plt
from datetime import datetime


class DataAnalyzer:
    def __init__(self, dataset_root):
        self.root = dataset_root
        self.data_types = ["train", "valid", "test"]
        self.colors = ["firebrick", "darkorange", "blueviolet"]
        self.get_class_names()
        self.get_bbox_data()

    def get_class_names(self):
        with open(f"{self.root}/data.yaml", 'r') as file:
            data = yaml.safe_load(file)
        self.class_dict = {index: name for index, name in enumerate(data['names'])}
        print(f"类别名称: {self.class_dict}")

    def get_bbox_data(self):
        self.analysis_datas = {}
        for data_type in self.data_types:
            all_analysis = {}
            labels_dir = f"{self.root}/{data_type}/labels"
            if not os.path.exists(labels_dir):
                print(f"警告: {labels_dir} 不存在")
                continue

            for lbl_file in os.listdir(labels_dir):
                if not lbl_file.endswith('.txt'):
                    continue
                with open(os.path.join(labels_dir, lbl_file), 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if not parts:
                            continue
                        cls_name = self.class_dict[int(parts[0])]
                        all_analysis[cls_name] = all_analysis.get(cls_name, 0) + 1
            self.analysis_datas[data_type] = all_analysis
            print(f"{data_type} 数据集统计: {all_analysis}")

    def plot_class_distribution(self, save_path=None):
        fig, axes = plt.subplots(1, 3, figsize=(20, 6))

        for idx, (data_type, ax) in enumerate(zip(self.data_types, axes)):
            if data_type not in self.analysis_datas or not self.analysis_datas[data_type]:
                ax.set_title(f"{data_type.upper()} - No data")
                ax.set_xlabel("Class Names", fontsize=12)
                ax.set_ylabel("Counts", fontsize=12)
                ax.set_xticks([])
                continue

            cls_names = list(self.analysis_datas[data_type].keys())
            counts = list(self.analysis_datas[data_type].values())

            bars = ax.bar(range(len(counts)), counts, color=self.colors[idx])
            ax.set_xlabel("Class Names", fontsize=12)
            ax.set_ylabel("Counts", fontsize=12)
            ax.set_title(f"{data_type.upper()} Dataset Distribution", fontsize=14)
            ax.set_xticks(range(len(cls_names)))
            ax.set_xticklabels(cls_names, rotation=45, ha='right')

            for bar, count in zip(bars, counts):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                        str(count), ha='center', va='bottom', fontsize=10)

        plt.tight_layout()

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ 图表已保存至: {save_path}")

        plt.show()
        return fig

    def print_statistics(self):
        print("\n=== 数据集统计信息 ===")
        for data_type in self.data_types:
            if data_type in self.analysis_datas and self.analysis_datas[data_type]:
                total = sum(self.analysis_datas[data_type].values())
                print(f"\n{data_type.upper()} 数据集:")
                print(f"  总标注数: {total}")
                print(f"  类别数: {len(self.analysis_datas[data_type])}")
                for cls, count in sorted(self.analysis_datas[data_type].items()):
                    print(f"    {cls}: {count}")


def analyze_dataset(dataset_root, save_dir="runs/analysis"):
    os.makedirs(save_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    analyzer = DataAnalyzer(dataset_root)
    analyzer.print_statistics()

    save_path = os.path.join(save_dir, f"class_distribution_{timestamp}.png")
    analyzer.plot_class_distribution(save_path=save_path)

    stats_file = os.path.join(save_dir, f"statistics_{timestamp}.txt")
    with open(stats_file, 'w', encoding='utf-8') as f:
        f.write("=== 垃圾分类数据集统计信息 ===\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"数据集路径: {dataset_root}\n\n")

        for data_type in analyzer.data_types:
            if data_type in analyzer.analysis_datas and analyzer.analysis_datas[data_type]:
                total = sum(analyzer.analysis_datas[data_type].values())
                f.write(f"\n{data_type.upper()} 数据集:\n")
                f.write(f"  总标注数: {total}\n")
                f.write(f"  类别数: {len(analyzer.analysis_datas[data_type])}\n")
                for cls, count in sorted(analyzer.analysis_datas[data_type].items()):
                    percentage = (count / total) * 100
                    f.write(f"    {cls}: {count} ({percentage:.2f}%)\n")

    print(f"\n✓ 统计信息已保存至: {stats_file}")
    return analyzer