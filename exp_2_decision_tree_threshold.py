import math
import argparse
import html
from pathlib import Path
from dataclasses import dataclass
from collections import Counter

@dataclass
class Node:
    is_leaf: bool
    label: str = None
    attr_index: int = None
    attr_name: str = None
    threshold: float = None
    gain: float = 0.0
    default_label: str = None
    left: object = None
    right: object = None

def load_dataset(file_path):
    samples = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            line = line.replace(",", " ")
            parts = line.split()
            features = tuple(float(x) for x in parts[:-1])
            label = parts[-1]
            samples.append((features, label))
    if not samples:
        raise ValueError(f"{file_path} 中没有有效数据")
    attr_count = len(samples[0][0])
    attr_names = [f"属性{i + 1}" for i in range(attr_count)]
    return samples, attr_names

def majority_label(samples):
    labels = [label for _, label in samples]
    return Counter(labels).most_common(1)[0][0]

def entropy(samples):
    total = len(samples)
    label_count = Counter(label for _, label in samples)
    result = 0.0
    for count in label_count.values():
        p = count / total
        result -= p * math.log2(p)
    return result

def split_by_threshold(samples, attr_index, threshold):
    left = []
    right = []
    for features, label in samples:
        if features[attr_index] <= threshold:
            left.append((features, label))
        else:
            right.append((features, label))
    return left, right

def information_gain_threshold(samples, attr_index, threshold):
    left, right = split_by_threshold(samples, attr_index, threshold)
    if not left or not right:
        return -1
    total = len(samples)
    base_entropy = entropy(samples)
    new_entropy = len(left) / total * entropy(left) + len(right) / total * entropy(right)
    return base_entropy - new_entropy

def candidate_thresholds(samples, attr_index):
    values = sorted(set(features[attr_index] for features, _ in samples))
    thresholds = []
    for i in range(len(values) - 1):
        thresholds.append((values[i] + values[i + 1]) / 2)
    return thresholds

def best_split_for_attr(samples, attr_index):
    best_gain = -1
    best_threshold = None
    for threshold in candidate_thresholds(samples, attr_index):
        gain = information_gain_threshold(samples, attr_index, threshold)
        if gain > best_gain:
            best_gain = gain
            best_threshold = threshold
    return best_threshold, best_gain

def find_best_split(samples, attr_names):
    best_attr = None
    best_threshold = None
    best_gain = -1
    for attr_index in range(len(attr_names)):
        threshold, gain = best_split_for_attr(samples, attr_index)
        if gain > best_gain:
            best_attr = attr_index
            best_threshold = threshold
            best_gain = gain
    return best_attr, best_threshold, best_gain

def build_tree(samples, attr_names, depth=0, max_depth=3, min_samples_split=2, min_gain=1e-9):
    labels = [label for _, label in samples]
    majority = majority_label(samples)
    if len(set(labels)) == 1:
        return Node(is_leaf=True, label=labels[0], default_label=labels[0])
    if depth >= max_depth:
        return Node(is_leaf=True, label=majority, default_label=majority)
    if len(samples) < min_samples_split:
        return Node(is_leaf=True, label=majority, default_label=majority)
    best_attr, best_threshold, best_gain = find_best_split(samples, attr_names)
    if best_attr is None or best_threshold is None or best_gain <= min_gain:
        return Node(is_leaf=True, label=majority, default_label=majority)
    left_samples, right_samples = split_by_threshold(samples, best_attr, best_threshold)
    node = Node(
        is_leaf=False,
        attr_index=best_attr,
        attr_name=attr_names[best_attr],
        threshold=best_threshold,
        gain=best_gain,
        default_label=majority
    )
    node.left = build_tree(left_samples, attr_names, depth + 1, max_depth, min_samples_split, min_gain)
    node.right = build_tree(right_samples, attr_names, depth + 1, max_depth, min_samples_split, min_gain)
    return node

def predict(tree, features):
    node = tree
    while not node.is_leaf:
        if features[node.attr_index] <= node.threshold:
            node = node.left
        else:
            node = node.right
    return node.label

def evaluate(tree, test_samples):
    correct = 0
    details = []
    for i, (features, true_label) in enumerate(test_samples, start=1):
        pred_label = predict(tree, features)
        is_correct = pred_label == true_label
        if is_correct:
            correct += 1
        details.append((i, features, true_label, pred_label, is_correct))
    accuracy = correct / len(test_samples) if test_samples else 0
    return accuracy, details

def tree_to_text(node, indent=""):
    lines = []
    if node.is_leaf:
        lines.append(f"{indent}类别：{node.label}")
        return lines
    lines.append(
        f"{indent}{node.attr_name} <= {node.threshold:.4f} ? "
        f"信息增益={node.gain:.6f}，默认类别={node.default_label}"
    )
    lines.append(f"{indent}├─ 是")
    lines.extend(tree_to_text(node.left, indent + "│  "))
    lines.append(f"{indent}└─ 否")
    lines.extend(tree_to_text(node.right, indent + "   "))
    return lines

def build_result_text(train_samples, test_samples, attr_names, tree, accuracy, details, max_depth):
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
    lines.append("二、根节点各属性最佳分裂值与信息增益")
    for i, name in enumerate(attr_names):
        threshold, gain = best_split_for_attr(train_samples, i)
        if threshold is None:
            lines.append(f"{name}: 无有效分裂值")
        else:
            lines.append(f"{name}: 最佳分裂值={threshold:.4f}, 信息增益={gain:.6f}")
    lines.append("")
    lines.append("三、最终根节点分裂信息")
    if tree.is_leaf:
        lines.append(f"根节点为叶子节点，类别={tree.label}")
    else:
        lines.append(f"分裂属性：{tree.attr_name}")
        lines.append(f"分裂值：{tree.threshold:.4f}")
        lines.append(f"信息增益：{tree.gain:.6f}")
    lines.append("")
    lines.append("四、ID3 决策树结构")
    lines.extend(tree_to_text(tree))
    lines.append("")
    lines.append("五、测试集分类结果")
    lines.append(f"分类准确率：{accuracy * 100:.2f}%")
    lines.append("")
    lines.append("| 序号 | 属性值 | 真实类别 | 预测类别 | 是否正确 |")
    lines.append("| ---: | --- | --- | --- | --- |")
    for index, features, true_label, pred_label, ok in details:
        feature_text = " ".join(str(x) for x in features)
        mark = "正确" if ok else "错误"
        lines.append(f"| {index} | {feature_text} | {true_label} | {pred_label} | {mark} |")
    lines.append("")
    lines.append("六、终止条件说明")
    lines.append("1. 若当前样本全部属于同一类别，则生成叶子节点。")
    lines.append(f"2. 若当前深度达到最大深度 max_depth={max_depth}，则停止划分。")
    lines.append("3. 若样本数量过少，则停止划分。")
    lines.append("4. 若最大信息增益过小，则停止划分。")
    lines.append("5. 停止划分后，叶子节点类别取当前样本中的多数类别。")
    return "\n".join(lines)

def count_leaves(node):
    if node.is_leaf:
        return 1
    return count_leaves(node.left) + count_leaves(node.right)

def tree_depth(node):
    if node.is_leaf:
        return 0
    return 1 + max(tree_depth(node.left), tree_depth(node.right))

def assign_positions(node, depth, counter, positions, edges):
    node_id = id(node)
    if node.is_leaf:
        x = counter[0]
        counter[0] += 1
        positions[node_id] = (x, depth, node)
        return x
    left_x = assign_positions(node.left, depth + 1, counter, positions, edges)
    right_x = assign_positions(node.right, depth + 1, counter, positions, edges)
    x = (left_x + right_x) / 2
    positions[node_id] = (x, depth, node)
    edges.append((node_id, id(node.left), f"<= {node.threshold:.2f}"))
    edges.append((node_id, id(node.right), f"> {node.threshold:.2f}"))
    return x

def svg_text(x, y, text, size=14, weight="normal", anchor="middle", color="#0b3558"):
    text = html.escape(str(text))
    return (
        f'<text x="{x}" y="{y}" font-family="Microsoft YaHei, SimHei, Arial" '
        f'font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{text}</text>'
    )

def create_tree_svg(tree, output_path):
    leaves = count_leaves(tree)
    depth = tree_depth(tree)
    x_gap = 220
    y_gap = 145
    margin_x = 110
    margin_y = 85
    node_w = 175
    node_h = 68
    width = max(900, margin_x * 2 + max(leaves - 1, 1) * x_gap)
    height = margin_y * 2 + depth * y_gap + 100
    positions = {}
    edges = []
    assign_positions(tree, 0, [0], positions, edges)
    parts = []
    parts.append('<?xml version="1.0" encoding="UTF-8"?>')
    parts.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">')
    parts.append(f'<rect x="0" y="0" width="{width}" height="{height}" fill="#eef7ff"/>')
    parts.append(svg_text(width / 2, 38, "ID3 决策树可视化结果", size=22, weight="bold"))
    for parent_id, child_id, edge_label in edges:
        px, py, _ = positions[parent_id]
        cx, cy, _ = positions[child_id]
        x1 = margin_x + px * x_gap
        y1 = margin_y + py * y_gap + node_h / 2
        x2 = margin_x + cx * x_gap
        y2 = margin_y + cy * y_gap - node_h / 2
        parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#3a7db8" stroke-width="2"/>')
        parts.append(svg_text((x1 + x2) / 2, (y1 + y2) / 2 - 6, edge_label, size=13, color="#9a4b00"))
    for node_id, (x_unit, depth_level, node) in positions.items():
        x = margin_x + x_unit * x_gap
        y = margin_y + depth_level * y_gap
        rect_x = x - node_w / 2
        rect_y = y - node_h / 2
        fill = "#ffffff" if not node.is_leaf else "#e8f8e8"
        stroke = "#2c5e91" if not node.is_leaf else "#2f8f2f"
        parts.append(
            f'<rect x="{rect_x}" y="{rect_y}" width="{node_w}" height="{node_h}" '
            f'rx="10" ry="10" fill="{fill}" stroke="{stroke}" stroke-width="2"/>'
        )
        if node.is_leaf:
            parts.append(svg_text(x, y - 5, "叶子节点", size=13, weight="bold"))
            parts.append(svg_text(x, y + 20, f"类别 = {node.label}", size=14, weight="bold", color="#1f7a1f"))
        else:
            parts.append(svg_text(x, y - 15, node.attr_name, size=15, weight="bold"))
            parts.append(svg_text(x, y + 7, f"分裂值 = {node.threshold:.2f}", size=12))
            parts.append(svg_text(x, y + 28, f"Gain = {node.gain:.3f}", size=12))
    parts.append("</svg>")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))

def main():
    parser = argparse.ArgumentParser(description="连续属性阈值划分 ID3 决策树实验")
    parser.add_argument("--train", default="traindata.txt", help="训练集文件路径")
    parser.add_argument("--test", default="testdata.txt", help="测试集文件路径")
    parser.add_argument("--out", default="exp2_decision_tree_threshold", help="输出文件名前缀")
    parser.add_argument("--max-depth", type=int, default=3, help="最大树深度")
    args = parser.parse_args()

    train_samples, attr_names = load_dataset(args.train)
    test_samples, _ = load_dataset(args.test)

    tree = build_tree(train_samples, attr_names, max_depth=args.max_depth)
    accuracy, details = evaluate(tree, test_samples)

    result_text = build_result_text(
        train_samples,
        test_samples,
        attr_names,
        tree,
        accuracy,
        details,
        args.max_depth
    )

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