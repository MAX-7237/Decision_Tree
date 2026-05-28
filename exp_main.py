import math
import argparse
import html
from pathlib import Path
from dataclasses import dataclass, field
from collections import Counter, defaultdict

@dataclass
class Node:
    is_leaf: bool
    label: str = None
    attr_index: int = None
    attr_name: str = None
    gain: float = 0.0
    default_label: str = None
    branches: dict = field(default_factory=dict)

def load_dataset(file_path):
    samples = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            line = line.replace(",", " ")
            parts = line.split()
            if len(parts) < 2:
                continue
            features = tuple(parts[:-1])
            label = parts[-1]
            samples.append((features, label))
    if not samples:
        raise ValueError(f"{file_path} 中没有有效数据")
    feature_count = len(samples[0][0])
    for features, _ in samples:
        if len(features) != feature_count:
            raise ValueError("数据列数不一致，请检查数据文件")
    attr_names = [f"属性{i + 1}" for i in range(feature_count)]
    return samples, attr_names

def entropy(samples):
    total = len(samples)
    label_count = Counter(label for _, label in samples)
    result = 0.0
    for count in label_count.values():
        p = count / total
        result -= p * math.log2(p)
    return result

def information_gain(samples, attr_index):
    base_entropy = entropy(samples)
    total = len(samples)
    value_groups = defaultdict(list)
    for features, label in samples:
        value_groups[features[attr_index]].append((features, label))
    conditional_entropy = 0.0
    for subset in value_groups.values():
        conditional_entropy += len(subset) / total * entropy(subset)
    return base_entropy - conditional_entropy

def majority_label(labels):
    return Counter(labels).most_common(1)[0][0]

def build_id3(samples, available_attrs, attr_names):
    labels = [label for _, label in samples]
    majority = majority_label(labels)
    if len(set(labels)) == 1:
        return Node(is_leaf=True, label=labels[0], default_label=labels[0])
    if not available_attrs:
        return Node(is_leaf=True, label=majority, default_label=majority)
    gains = [(information_gain(samples, attr), attr) for attr in available_attrs]
    best_gain, best_attr = max(gains, key=lambda x: (x[0], -x[1]))
    if best_gain <= 1e-12:
        return Node(is_leaf=True, label=majority, default_label=majority)
    node = Node(
        is_leaf=False,
        attr_index=best_attr,
        attr_name=attr_names[best_attr],
        gain=best_gain,
        default_label=majority
    )
    values = sorted(set(features[best_attr] for features, _ in samples))
    next_attrs = [attr for attr in available_attrs if attr != best_attr]
    for value in values:
        subset = [(features, label) for features, label in samples if features[best_attr] == value]
        if subset:
            node.branches[value] = build_id3(subset, next_attrs, attr_names)
        else:
            node.branches[value] = Node(is_leaf=True, label=majority, default_label=majority)
    return node

def predict(tree, features):
    node = tree
    while not node.is_leaf:
        value = features[node.attr_index]
        if value in node.branches:
            node = node.branches[value]
        else:
            return node.default_label
    return node.label

def evaluate(tree, test_samples):
    correct = 0
    details = []
    for index, (features, true_label) in enumerate(test_samples, start=1):
        pred_label = predict(tree, features)
        is_correct = pred_label == true_label
        if is_correct:
            correct += 1
        details.append((index, features, true_label, pred_label, is_correct))
    accuracy = correct / len(test_samples) if test_samples else 0
    return accuracy, details

def tree_to_text(node, indent=""):
    lines = []
    if node.is_leaf:
        lines.append(f"{indent}类别：{node.label}")
        return lines
    lines.append(f"{indent}{node.attr_name} ？ 信息增益={node.gain:.6f}，默认类别={node.default_label}")
    for value, child in node.branches.items():
        lines.append(f"{indent}├─ {node.attr_name} = {value}")
        lines.extend(tree_to_text(child, indent + "│  "))
    return lines

def build_result_text(train_samples, test_samples, attr_names, tree, accuracy, details):
    lines = []
    lines.append("实验二：ID3 决策树实验结果")
    lines.append("=" * 70)
    lines.append("")
    lines.append("一、数据集信息")
    lines.append(f"训练集样本数：{len(train_samples)}")
    lines.append(f"测试集样本数：{len(test_samples)}")
    lines.append(f"属性数量：{len(attr_names)}")
    lines.append(f"属性名称：{', '.join(attr_names)}")
    lines.append("说明：前四列为属性，第五列为类别标签。")
    lines.append("")
    lines.append("二、根节点各属性信息增益")
    for i, name in enumerate(attr_names):
        gain = information_gain(train_samples, i)
        lines.append(f"{name}: {gain:.6f}")
    lines.append("")
    lines.append("三、ID3 决策树结构")
    lines.extend(tree_to_text(tree))
    lines.append("")
    lines.append("四、测试集分类结果")
    lines.append(f"分类准确率：{accuracy * 100:.2f}%")
    lines.append("")
    lines.append("| 序号 | 属性值 | 真实类别 | 预测类别 | 是否正确 |")
    lines.append("| ---: | --- | --- | --- | --- |")
    for index, features, true_label, pred_label, is_correct in details:
        mark = "正确" if is_correct else "错误"
        feature_text = " ".join(features)
        lines.append(f"| {index} | {feature_text} | {true_label} | {pred_label} | {mark} |")
    lines.append("")
    lines.append("五、终止条件说明")
    lines.append("1. 若当前样本全部属于同一类别，则生成叶子节点。")
    lines.append("2. 若已经没有可继续划分的属性，则以当前样本中的多数类别作为叶子节点类别。")
    lines.append("3. 若最大信息增益小于等于 0，则继续划分意义不大，生成叶子节点。")
    lines.append("4. 若测试时遇到训练集中未出现过的属性取值，则使用当前节点中的多数类别作为默认预测。")
    return "\n".join(lines)

def count_leaves(node):
    if node.is_leaf or not node.branches:
        return 1
    return sum(count_leaves(child) for child in node.branches.values())

def max_depth(node):
    if node.is_leaf or not node.branches:
        return 0
    return 1 + max(max_depth(child) for child in node.branches.values())

def assign_positions(node, depth, counter, positions, edges):
    node_id = id(node)
    if node.is_leaf or not node.branches:
        x = counter[0]
        counter[0] += 1
        positions[node_id] = (x, depth, node)
        return x
    child_xs = []
    for value, child in node.branches.items():
        child_x = assign_positions(child, depth + 1, counter, positions, edges)
        child_xs.append(child_x)
        edges.append((node_id, id(child), value))
    x = sum(child_xs) / len(child_xs)
    positions[node_id] = (x, depth, node)
    return x

def svg_text(x, y, text, size=14, weight="normal", anchor="middle", color="#0b3558"):
    text = html.escape(str(text))
    return (
        f'<text x="{x}" y="{y}" font-family="Microsoft YaHei, SimHei, Arial" '
        f'font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{text}</text>'
    )

def collect_rules(node, path=None):
    """收集从根节点到叶子节点的所有决策规则"""
    if path is None:
        path = []
    rules = []
    if node.is_leaf:
        rules.append((path, node.label))
        return rules
    for value, child in node.branches.items():
        condition = f"{node.attr_name} = {value}"
        rules.extend(collect_rules(child, path + [condition]))
    return rules


def create_tree_svg(tree, output_path, max_cols=5):
    """
    生成更紧凑的决策树可视化图。
    不再把所有叶节点横向排成一行，而是将每条规则自动换行排列。
    """
    rules = collect_rules(tree)

    card_w = 230
    card_h = 95
    x_gap = 35
    y_gap = 35
    margin_x = 60
    margin_y = 50

    cols = min(max_cols, max(1, len(rules)))
    rows = (len(rules) + cols - 1) // cols

    width = margin_x * 2 + cols * card_w + (cols - 1) * x_gap
    height = 210 + rows * card_h + (rows - 1) * y_gap + margin_y

    root_w = 260
    root_h = 70
    root_x = width / 2 - root_w / 2
    root_y = 70

    parts = []
    parts.append('<?xml version="1.0" encoding="UTF-8"?>')
    parts.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">')
    parts.append(f'<rect x="0" y="0" width="{width}" height="{height}" fill="#eef7ff"/>')

    parts.append(
        f'<text x="{width / 2}" y="35" font-family="Microsoft YaHei, SimHei, Arial" '
        f'font-size="22" font-weight="bold" text-anchor="middle" fill="#0b3558">'
        f'ID3 决策树可视化结果</text>'
    )

    # 根节点
    parts.append(
        f'<rect x="{root_x}" y="{root_y}" width="{root_w}" height="{root_h}" '
        f'rx="12" ry="12" fill="#ffffff" stroke="#2c5e91" stroke-width="2"/>'
    )

    if tree.is_leaf:
        root_text_1 = "叶子节点"
        root_text_2 = f"类别 = {tree.label}"
    else:
        root_text_1 = f"根节点：{tree.attr_name}"
        root_text_2 = f"信息增益 = {tree.gain:.6f}"

    parts.append(
        f'<text x="{width / 2}" y="{root_y + 28}" font-family="Microsoft YaHei, SimHei, Arial" '
        f'font-size="15" font-weight="bold" text-anchor="middle" fill="#0b3558">{html.escape(root_text_1)}</text>'
    )
    parts.append(
        f'<text x="{width / 2}" y="{root_y + 52}" font-family="Microsoft YaHei, SimHei, Arial" '
        f'font-size="13" text-anchor="middle" fill="#0b3558">{html.escape(root_text_2)}</text>'
    )

    start_y = 190

    for i, (path, label) in enumerate(rules):
        row = i // cols
        col = i % cols

        x = margin_x + col * (card_w + x_gap)
        y = start_y + row * (card_h + y_gap)

        card_center_x = x + card_w / 2

        # 根节点到规则卡片的连接线
        parts.append(
            f'<line x1="{width / 2}" y1="{root_y + root_h}" '
            f'x2="{card_center_x}" y2="{y}" '
            f'stroke="#8bb8df" stroke-width="1.5" opacity="0.65"/>'
        )

        # 规则卡片
        parts.append(
            f'<rect x="{x}" y="{y}" width="{card_w}" height="{card_h}" '
            f'rx="10" ry="10" fill="#ffffff" stroke="#3a7db8" stroke-width="1.8"/>'
        )

        parts.append(
            f'<text x="{card_center_x}" y="{y + 22}" font-family="Microsoft YaHei, SimHei, Arial" '
            f'font-size="13" font-weight="bold" text-anchor="middle" fill="#0b3558">'
            f'规则 {i + 1}</text>'
        )

        # 显示决策路径
        text_y = y + 45
        for condition in path[-2:]:
            parts.append(
                f'<text x="{x + 15}" y="{text_y}" font-family="Microsoft YaHei, SimHei, Arial" '
                f'font-size="12" text-anchor="start" fill="#0b3558">'
                f'{html.escape(condition)}</text>'
            )
            text_y += 18

        # 如果路径太长，提示省略
        if len(path) > 2:
            parts.append(
                f'<text x="{x + 15}" y="{text_y}" font-family="Microsoft YaHei, SimHei, Arial" '
                f'font-size="11" text-anchor="start" fill="#666666">...</text>'
            )

        # 类别
        parts.append(
            f'<text x="{card_center_x}" y="{y + card_h - 14}" font-family="Microsoft YaHei, SimHei, Arial" '
            f'font-size="13" font-weight="bold" text-anchor="middle" fill="#1f7a1f">'
            f'类别 = {html.escape(str(label))}</text>'
        )

    parts.append("</svg>")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))

def main():
    parser = argparse.ArgumentParser(description="ID3 决策树实验")
    parser.add_argument("--train", default=r"C:\Users\33946\Desktop\UESTC\人工智能方法\Exp2\traindata.txt", help="训练集文件路径")
    parser.add_argument("--test", default=r"C:\Users\33946\Desktop\UESTC\人工智能方法\Exp2\testdata.txt", help="测试集文件路径")
    parser.add_argument("--out", default="exp2_decision_tree", help="输出文件名前缀")
    args = parser.parse_args()
    train_path = Path(args.train)
    test_path = Path(args.test)
    train_samples, attr_names = load_dataset(train_path)
    test_samples, _ = load_dataset(test_path)
    available_attrs = list(range(len(attr_names)))
    tree = build_id3(train_samples, available_attrs, attr_names)
    accuracy, details = evaluate(tree, test_samples)
    result_text = build_result_text(train_samples, test_samples, attr_names, tree, accuracy, details)
    txt_path = Path(f"{args.out}_result.txt")
    svg_path = Path(f"{args.out}_tree.svg")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(result_text)
    create_tree_svg(tree, svg_path)
    print(result_text)
    print()
    print(f"实验结果已保存到：{txt_path}")
    print(f"决策树可视化已保存到：{svg_path}")

if __name__ == "__main__":
    main()