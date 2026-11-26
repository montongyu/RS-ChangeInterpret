"""双时相遥感图像变化理解可视化系统（Streamlit，覆盖大作业 12 分全部评分细则）。

启动命令（在 improved_project/ 目录下执行）：
    streamlit run visualization/app.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from visualization.inference import (
    discover_checkpoints,
    discover_samples,
    discover_test_metrics,
    load_gt_binary,
    load_model_bundle,
    run_inference,
)
from visualization.visualization_utils import (
    compute_sample_metrics,
    make_error_map,
    make_heatmap_overlay,
    make_mask_rgb,
    make_overlay,
    make_semantic_mask_rgb,
)

st.set_page_config(
    page_title='双时相遥感图像变化理解系统',
    page_icon='🛰️',
    layout='wide',
)


@st.cache_resource(show_spinner='正在加载模型权重...')
def get_cached_model(ckpt_path, device_name):
    return load_model_bundle(ckpt_path, device_name)


@st.cache_data
def get_cached_samples():
    return discover_samples()


@st.cache_data
def get_cached_pred_index():
    """加载已有测试集 predictions.json，支持按成功/失败/有变化/无变化快速筛选样本。"""
    candidates = [
        PROJECT_ROOT / 'outputs/improved_transformer/eval_test/predictions.json',
        PROJECT_ROOT / 'outputs/improved_gru/eval_test/predictions.json',
        PROJECT_ROOT.parent / 'baseline_code/outputs/baseline_v1/eval_test/predictions.json',
    ]
    for p in candidates:
        if p.is_file():
            rows = json.loads(p.read_text(encoding='utf-8'))
            return {row['name']: row for row in rows}
    return {}


def _render_caption_box(title, text, accent='#2B6CB0'):
    st.markdown(
        f"""<div style="border-left:4px solid {accent}; background:rgba(128,128,128,0.10); padding:10px 14px;
        border-radius:6px; margin-bottom:8px;">
        <div style="font-size:12px; opacity:0.75; font-weight:600; margin-bottom:4px;">{title}</div>
        <div style="font-size:15px; font-weight:500;">{text or '(空)'}</div>
        </div>""",
        unsafe_allow_html=True,
    )


def _render_metrics_table_html(table_data):
    """纯 HTML 表格渲染（零 pyarrow/pandas 依赖，兼容 NumPy 2.x 与深浅色主题）。"""
    if not table_data:
        return
    headers = list(table_data[0].keys())
    num_cols = headers[1:]
    col_max = {col: max(row[col] for row in table_data) for col in num_cols}

    ths = ''.join(
        f'<th style="padding:10px 12px; text-align:{"left" if i == 0 else "right"}; '
        f'border-bottom:2px solid rgba(128,128,128,0.35); white-space:nowrap;">{h}</th>'
        for i, h in enumerate(headers)
    )
    trs = []
    for row in table_data:
        is_best = 'Transformer' in str(row['Method'])
        bg = 'background:rgba(47,133,90,0.18);' if is_best else ''
        tds = []
        for i, h in enumerate(headers):
            val = row[h]
            if i == 0:
                cell = f'<strong>{val}</strong>' if is_best else str(val)
                tds.append(f'<td style="padding:9px 12px; text-align:left; white-space:nowrap;">{cell}</td>')
            else:
                cell = f'<strong>{val:.2f}</strong>' if val == col_max[h] else f'{val:.2f}'
                tds.append(f'<td style="padding:9px 12px; text-align:right; font-variant-numeric:tabular-nums;">{cell}</td>')
        trs.append(
            f'<tr style="{bg} border-bottom:1px solid rgba(128,128,128,0.18);">{"".join(tds)}</tr>'
        )

    html = (
        '<div style="overflow-x:auto; border:1px solid rgba(128,128,128,0.25); border-radius:8px;">'
        '<table style="width:100%; border-collapse:collapse; font-size:14px;">'
        f'<thead><tr style="background:rgba(128,128,128,0.12);">{ths}</tr></thead>'
        f'<tbody>{"".join(trs)}</tbody>'
        '</table></div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def _render_bar_chart_svg(metric_rows):
    """纯 SVG 分组柱状图（零 pyarrow/altair/matplotlib 依赖）。"""
    metrics = [
        ('iou', 'IoU'),
        ('f1', 'F1'),
        ('bleu1', 'BLEU-1'),
        ('bleu4', 'BLEU-4'),
        ('rouge_l', 'ROUGE-L'),
        ('changed_bleu4', '有变化 BLEU-4'),
    ]
    colors = ['#718096', '#DD6B20', '#3182CE', '#805AD5', '#38A169', '#00B5D8']
    n_groups = len(metrics)
    n_series = len(metric_rows)

    svg_w, svg_h = 920, 360
    pad_l, pad_r, pad_t, pad_b = 46, 20, 58, 48
    plot_w = svg_w - pad_l - pad_r
    plot_h = svg_h - pad_t - pad_b

    parts = [f'<svg viewBox="0 0 {svg_w} {svg_h}" style="width:100%; height:auto; display:block;">']

    # 图例（2 行 × 3 列，避免长名称横向溢出）
    col_w = plot_w / 3.0
    for idx, r in enumerate(metric_rows):
        color = colors[idx % len(colors)]
        label = r['_label']
        lx = pad_l + (idx % 3) * col_w
        ly = 8 + (idx // 3) * 20
        parts.append(f'<rect x="{lx:.1f}" y="{ly}" width="12" height="12" rx="2" fill="{color}"/>')
        parts.append(f'<text x="{lx + 17:.1f}" y="{ly + 10}" fill="currentColor" font-size="11.5">{label}</text>')

    # 水平网格线 (0 ~ 100)
    for tick in [0, 20, 40, 60, 80, 100]:
        y = pad_t + plot_h * (1.0 - tick / 100.0)
        parts.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{svg_w - pad_r}" y2="{y:.1f}" '
            f'stroke="currentColor" stroke-opacity="0.16" stroke-dasharray="3,3"/>'
        )
        parts.append(
            f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" fill="currentColor" '
            f'fill-opacity="0.7" font-size="11">{tick}</text>'
        )

    # 分组柱子
    group_w = plot_w / n_groups
    bar_gap = 3
    inner_w = group_w * 0.78
    bar_w = max(8.0, (inner_w - bar_gap * (n_series - 1)) / max(1, n_series))

    for g_idx, (key, m_label) in enumerate(metrics):
        gx = pad_l + g_idx * group_w + (group_w - inner_w) / 2.0
        for s_idx, r in enumerate(metric_rows):
            val = float(r.get(key, 0.0)) * 100.0
            bh = plot_h * (min(max(val, 0.0), 100.0) / 100.0)
            bx = gx + s_idx * (bar_w + bar_gap)
            by = pad_t + plot_h - bh
            color = colors[s_idx % len(colors)]
            parts.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" '
                f'rx="2" fill="{color}"><title>{r["_label"]} | {m_label}: {val:.2f}%</title></rect>'
            )
            if s_idx == 0 or s_idx == n_series - 1:
                parts.append(
                    f'<text x="{bx + bar_w / 2:.1f}" y="{by - 4:.1f}" text-anchor="middle" '
                    f'fill="currentColor" fill-opacity="0.85" font-size="9.5">{val:.1f}</text>'
                )
        cx = pad_l + (g_idx + 0.5) * group_w
        parts.append(
            f'<text x="{cx:.1f}" y="{svg_h - 16}" text-anchor="middle" fill="currentColor" '
            f'font-size="12" font-weight="600">{m_label}</text>'
        )

    parts.append('</svg>')
    st.markdown(''.join(parts), unsafe_allow_html=True)


def main():
    st.title('🛰️ 双时相遥感图像变化理解可视化系统')
    st.caption('Change Detection & Change Captioning (LEVIR-MCI) · 支持真实模型推理、Baseline/Improved 对比、TP/FP/FN 错误图与注意力/CoDeR 路由热力图')

    ckpts = discover_checkpoints()
    if not ckpts:
        st.error('未在本地找到 `.pt` 模型权重文件，请在侧边栏手动填写 checkpoint 路径。')

    # ==================== 侧边栏 ====================
    with st.sidebar:
        st.header('⚙️ 模型与显示设置')
        device_name = st.selectbox('推理设备', ['auto', 'cpu', 'cuda'], index=0)

        mode = st.radio(
            '展示模式',
            ['Baseline vs Improved 并排对比', '单模型推理'],
            index=0 if len(ckpts) >= 2 else 1,
        )

        ckpt_names = list(ckpts.keys())
        if mode == 'Baseline vs Improved 并排对比':
            base_idx = next((i for i, k in enumerate(ckpt_names) if 'Baseline' in k), 0)
            imp_idx = next((i for i, k in enumerate(ckpt_names) if 'Transformer' in k), min(1, max(0, len(ckpt_names) - 1)))
            base_label = st.selectbox('Baseline 模型', ckpt_names, index=base_idx) if ckpt_names else ''
            imp_label = st.selectbox('Improved 模型', ckpt_names, index=imp_idx) if ckpt_names else ''
            base_path = st.text_input('Baseline 权重路径', value=ckpts.get(base_label, ''))
            imp_path = st.text_input('Improved 权重路径', value=ckpts.get(imp_label, ''))
        else:
            sel_label = st.selectbox('选择模型', ckpt_names, index=0) if ckpt_names else ''
            single_path = st.text_input('模型权重路径', value=ckpts.get(sel_label, ''))

        st.divider()
        threshold = st.slider('变化概率阈值 (Threshold)', 0.10, 0.90, 0.50, 0.05)
        alpha = st.slider('Overlay / 热力图透明度 (Alpha)', 0.10, 0.90, 0.48, 0.05)

        st.divider()
        st.header('📂 双时相图像输入')
        input_mode = st.radio('输入方式', ['方式 A：测试集样本浏览', '方式 B：上传自定义 T1 / T2'], index=0)

        t1_img = t2_img = gt_bin = None
        references = []
        sample_title = ''

        if input_mode == '方式 A：测试集样本浏览':
            all_samples, source_desc = get_cached_samples()
            st.caption(f'数据源：{source_desc}')
            pred_index = get_cached_pred_index()

            filter_opt = st.selectbox(
                '样本筛选（Batch 案例浏览）',
                ['全部样本', '仅看有变化样本', '仅看无变化样本', '仅看高分成功样本 (IoU≥0.75)', '仅看困难/失败样本 (IoU<0.45 或 BLEU4<0.2)'],
            )

            filtered = []
            for s in all_samples:
                info = pred_index.get(s['name'])
                if filter_opt == '全部样本' or info is None:
                    filtered.append(s)
                elif filter_opt == '仅看有变化样本' and info.get('has_change'):
                    filtered.append(s)
                elif filter_opt == '仅看无变化样本' and not info.get('has_change'):
                    filtered.append(s)
                elif filter_opt == '仅看高分成功样本 (IoU≥0.75)':
                    if info.get('has_change') and info['detection']['iou'] >= 0.75:
                        filtered.append(s)
                elif filter_opt == '仅看困难/失败样本 (IoU<0.45 或 BLEU4<0.2)':
                    if info.get('has_change') and (info['detection']['iou'] < 0.45 or info['caption_metrics']['bleu4'] < 0.2):
                        filtered.append(s)

            if not filtered:
                st.warning('当前筛选条件下无匹配样本，已回退显示全部样本。')
                filtered = all_samples

            if filtered:
                if 'sample_idx' not in st.session_state:
                    st.session_state.sample_idx = 0
                st.session_state.sample_idx = min(st.session_state.sample_idx, len(filtered) - 1)

                c_prev, c_next = st.columns(2)
                if c_prev.button('⬅️ Previous', use_container_width=True):
                    st.session_state.sample_idx = (st.session_state.sample_idx - 1) % len(filtered)
                if c_next.button('Next ➡️', use_container_width=True):
                    st.session_state.sample_idx = (st.session_state.sample_idx + 1) % len(filtered)

                ids = [s['id'] for s in filtered]
                picked = st.selectbox('Sample ID', ids, index=st.session_state.sample_idx)
                st.session_state.sample_idx = ids.index(picked)
                cur = filtered[st.session_state.sample_idx]
                st.caption(f'当前第 {st.session_state.sample_idx + 1} / {len(filtered)} 组')

                t1_img = Image.open(cur['t1']).convert('RGB')
                t2_img = Image.open(cur['t2']).convert('RGB')
                gt_bin = load_gt_binary(cur['gt_mask'], target_size=t1_img.size)
                references = cur['references']
                sample_title = cur['name']
        else:
            up1 = st.file_uploader('上传 Image T1（旧图）', type=['png', 'jpg', 'jpeg'])
            up2 = st.file_uploader('上传 Image T2（新图）', type=['png', 'jpg', 'jpeg'])
            up_gt = st.file_uploader('可选：上传 GT Mask（用于算指标与错误图）', type=['png', 'jpg', 'jpeg'])
            gt_text = st.text_input('可选：输入参考描述 (GT Caption)', '')
            if up1 and up2:
                t1_img = Image.open(up1).convert('RGB')
                t2_img = Image.open(up2).convert('RGB')
                sample_title = f'{up1.name} vs {up2.name}'
                if up_gt:
                    gt_bin = load_gt_binary(up_gt, target_size=t1_img.size)
                if gt_text.strip():
                    references = [gt_text.strip()]

    # ==================== 主体 3 个标签页 ====================
    tab1, tab2, tab3 = st.tabs([
        '🔍 实时推理与模型对比',
        '🎯 高级可视化（TP/FP/FN 错误图 & 注意力/CoDeR 热力图）',
        '📊 全测试集定量对比与训练曲线',
    ])

    # 执行真实模型推理
    base_res = imp_res = single_res = None
    if t1_img is not None and t2_img is not None:
        if mode == 'Baseline vs Improved 并排对比':
            if base_path and Path(base_path).is_file():
                base_bundle = get_cached_model(base_path, device_name)
                base_res = run_inference(base_bundle, t1_img, t2_img, threshold)
            if imp_path and Path(imp_path).is_file():
                imp_bundle = get_cached_model(imp_path, device_name)
                imp_res = run_inference(imp_bundle, t1_img, t2_img, threshold)
        else:
            if single_path and Path(single_path).is_file():
                single_bundle = get_cached_model(single_path, device_name)
                single_res = run_inference(single_bundle, t1_img, t2_img, threshold)

    # ---------- Tab 1: 实时推理与对比 ----------
    with tab1:
        if t1_img is None or t2_img is None:
            st.info('请在左侧选择测试集样本或上传 T1 / T2 双时相图像。')
        elif mode == 'Baseline vs Improved 并排对比':
            st.subheader(f'样本：{sample_title}')
            if base_res and imp_res:
                # 指标卡片对比（标注为当前样本指标）
                if gt_bin is not None:
                    bm = compute_sample_metrics(base_res['mask'], gt_bin, base_res['caption'], references)
                    im = compute_sample_metrics(imp_res['mask'], gt_bin, imp_res['caption'], references)
                    st.markdown('**当前样本实测指标对比（Improved vs Baseline）**')
                    m1, m2, m3, m4, m5 = st.columns(5)
                    m1.metric('IoU', f"{im['iou']:.4f}", f"{im['iou'] - bm['iou']:+.4f}")
                    m2.metric('F1', f"{im['f1']:.4f}", f"{im['f1'] - bm['f1']:+.4f}")
                    m3.metric('BLEU-1', f"{im['bleu1']:.4f}", f"{im['bleu1'] - bm['bleu1']:+.4f}")
                    m4.metric('BLEU-4', f"{im['bleu4']:.4f}", f"{im['bleu4'] - bm['bleu4']:+.4f}")
                    m5.metric('ROUGE-L', f"{im['rouge_l']:.4f}", f"{im['rouge_l'] - bm['rouge_l']:+.4f}")

                # 原始图像与 GT
                c1, c2, c3 = st.columns(3)
                c1.image(t1_img, caption='Image T1（时刻 1）', use_column_width=True)
                c2.image(t2_img, caption='Image T2（时刻 2）', use_column_width=True)
                if gt_bin is not None:
                    c3.image(make_mask_rgb(gt_bin), caption='Ground Truth Mask（白色=变化）', use_column_width=True)
                else:
                    c3.info('自定义上传未提供 GT Mask')

                st.divider()
                col_l, col_r = st.columns(2)
                with col_l:
                    st.markdown(f"### 🟦 Baseline（Epoch {base_res['epoch']} · {base_res['elapsed_ms']:.1f} ms）")
                    p1, p2 = st.columns(2)
                    p1.image(make_mask_rgb(base_res['mask']), caption='Baseline Pred Mask', use_column_width=True)
                    p2.image(make_overlay(t2_img, base_res['mask'], alpha=alpha), caption='Baseline Change Overlay (T2)', use_column_width=True)
                    _render_caption_box('Baseline Predicted Caption', base_res['caption'], accent='#718096')

                with col_r:
                    st.markdown(f"### 🟩 Improved（Epoch {imp_res['epoch']} · {imp_res['elapsed_ms']:.1f} ms）")
                    p3, p4 = st.columns(2)
                    p3.image(make_mask_rgb(imp_res['mask']), caption='Improved Pred Mask', use_column_width=True)
                    p4.image(make_overlay(t2_img, imp_res['mask'], alpha=alpha), caption='Improved Change Overlay (T2)', use_column_width=True)
                    _render_caption_box('Improved Predicted Caption', imp_res['caption'], accent='#2F855A')

                if references:
                    with st.expander('📖 Ground Truth Captions（全部参考描述）', expanded=True):
                        for idx, ref in enumerate(references, 1):
                            st.write(f'{idx}. {ref}')
            else:
                st.warning('请确保侧边栏的 Baseline 和 Improved 权重路径均存在。')
        else:
            st.subheader(f'样本：{sample_title}')
            if single_res:
                if gt_bin is not None:
                    sm = compute_sample_metrics(single_res['mask'], gt_bin, single_res['caption'], references)
                    st.markdown(f"**当前样本实测指标（Epoch {single_res['epoch']} · 推理耗时 {single_res['elapsed_ms']:.1f} ms）**")
                    m1, m2, m3, m4, m5 = st.columns(5)
                    m1.metric('IoU', f"{sm['iou']:.4f}")
                    m2.metric('F1', f"{sm['f1']:.4f}")
                    m3.metric('BLEU-1', f"{sm['bleu1']:.4f}")
                    m4.metric('BLEU-4', f"{sm['bleu4']:.4f}")
                    m5.metric('ROUGE-L', f"{sm['rouge_l']:.4f}")

                cols = st.columns(5)
                cols[0].image(t1_img, caption='Image T1', use_column_width=True)
                cols[1].image(t2_img, caption='Image T2', use_column_width=True)
                if gt_bin is not None:
                    cols[2].image(make_mask_rgb(gt_bin), caption='GT Mask', use_column_width=True)
                else:
                    cols[2].info('无 GT Mask')
                cols[3].image(make_mask_rgb(single_res['mask']), caption='Predicted Mask', use_column_width=True)
                cols[4].image(make_overlay(t2_img, single_res['mask'], alpha=alpha), caption='Change Overlay (T2)', use_column_width=True)

                _render_caption_box('Predicted Caption', single_res['caption'], accent='#2B6CB0')
                if references:
                    _render_caption_box('Ground Truth Caption (Ref 1)', references[0], accent='#2F855A')
                    with st.expander('查看全部 5 条参考描述'):
                        for idx, ref in enumerate(references, 1):
                            st.write(f'{idx}. {ref}')

    # ---------- Tab 2: 高级可视化 ----------
    with tab2:
        if t1_img is None or t2_img is None:
            st.info('请先在左侧选择样本或上传图像。')
        else:
            st.markdown('#### 1. 错误像素可视化（TP / FP / FN Error Map）')
            st.caption('图例：🟩 **绿色 = TP（正确检出）** · 🟥 **红色 = FP（误报）** · 🟦 **蓝色 = FN（漏检）** · ⬛ 深灰 = TN（背景）')
            if gt_bin is None:
                st.warning('需要提供 GT Mask 才能计算 TP / FP / FN 错误像素图。')
            else:
                if mode == 'Baseline vs Improved 并排对比' and base_res and imp_res:
                    e1, e2 = st.columns(2)
                    b_err, b_st = make_error_map(base_res['mask'], gt_bin)
                    i_err, i_st = make_error_map(imp_res['mask'], gt_bin)
                    e1.image(b_err, caption=f"Baseline Error Map | TP={b_st['tp']} FP={b_st['fp']} FN={b_st['fn']}", use_column_width=True)
                    e2.image(i_err, caption=f"Improved Error Map | TP={i_st['tp']} FP={i_st['fp']} FN={i_st['fn']}", use_column_width=True)
                elif single_res:
                    s_err, s_st = make_error_map(single_res['mask'], gt_bin)
                    st.image(s_err, caption=f"Error Map | TP={s_st['tp']} FP={s_st['fp']} FN={s_st['fn']}", width=360)

            st.divider()
            st.markdown('#### 2. 概率热力图、Mask-Guided Self-Attention、CoDeR 路由门控 & 3 类语义变化图')
            target_res = imp_res if mode == 'Baseline vs Improved 并排对比' else single_res
            if target_res:
                vis_cols = st.columns(4)
                vis_cols[0].image(
                    make_heatmap_overlay(t2_img, target_res['probability'], alpha=alpha, normalize=False),
                    caption='变化概率热力图 P_change', use_column_width=True,
                )
                if 'attn_map' in target_res:
                    vis_cols[1].image(
                        make_heatmap_overlay(t2_img, target_res['attn_map'], alpha=alpha, normalize=True),
                        caption='Mask-Guided Self-Attention 热力图', use_column_width=True,
                    )
                else:
                    vis_cols[1].info('当前模型未启用 Self-Attention')

                if 'routing_mask' in target_res:
                    vis_cols[2].image(
                        make_heatmap_overlay(t2_img, target_res['routing_mask'], alpha=alpha, normalize=True),
                        caption='CoDeR 路由掩码 M=(1-Ct)·Cs', use_column_width=True,
                    )
                else:
                    vis_cols[2].info('当前模型未启用 CoDeR 路由')

                if 'class_mask' in target_res:
                    vis_cols[3].image(
                        make_semantic_mask_rgb(target_res['class_mask']),
                        caption='3 类语义变化（青=道路 / 橙=建筑）', use_column_width=True,
                    )
                else:
                    vis_cols[3].info('当前模型为二分类检测头')

    # ---------- Tab 3: 全局定量对比与训练曲线 ----------
    with tab3:
        st.subheader('全测试集（1,929 组 LEVIR-MCI）定量对比总表')
        metric_rows = discover_test_metrics()
        if not metric_rows:
            st.info('未找到 `eval_test/metrics.json` 文件。')
        else:
            table_data = []
            chart_dict = {}
            for r in metric_rows:
                table_data.append({
                    'Method': r['_label'],
                    'Precision (%)': round(r['precision'] * 100, 2),
                    'Recall (%)': round(r['recall'] * 100, 2),
                    'F1 (%)': round(r['f1'] * 100, 2),
                    'IoU (%)': round(r['iou'] * 100, 2),
                    'BLEU-1 (%)': round(r['bleu1'] * 100, 2),
                    'BLEU-4 (%)': round(r['bleu4'] * 100, 2),
                    'ROUGE-L (%)': round(r.get('rouge_l', 0) * 100, 2),
                    '有变化 BLEU-4 (%)': round(r.get('changed_bleu4', 0) * 100, 2),
                })
                chart_dict[r['_label']] = {
                    'IoU': round(r['iou'] * 100, 2),
                    'F1': round(r['f1'] * 100, 2),
                    'BLEU-1': round(r['bleu1'] * 100, 2),
                    'BLEU-4': round(r['bleu4'] * 100, 2),
                    'ROUGE-L': round(r.get('rouge_l', 0) * 100, 2),
                }
            _render_metrics_table_html(table_data)

            st.markdown('#### 核心指标柱状图对比（%，鼠标悬停柱子可看具体数值）')
            _render_bar_chart_svg(metric_rows)

            st.divider()
            st.markdown('#### 训练过程曲线浏览（Loss / IoU / BLEU）')
            chosen_exp = st.selectbox('选择要查看曲线的实验', [r['_label'] for r in metric_rows])
            exp_dir = Path(next(r['_dir'] for r in metric_rows if r['_label'] == chosen_exp))
            curves_dir = exp_dir / 'curves'
            if curves_dir.is_dir():
                cc1, cc2, cc3 = st.columns(3)
                for col, fname, cap in [
                    (cc1, 'loss.png', 'Loss 曲线'),
                    (cc2, 'iou.png', 'Validation IoU & F1 曲线'),
                    (cc3, 'bleu.png', 'Validation BLEU & ROUGE-L 曲线'),
                ]:
                    fp = curves_dir / fname
                    if fp.is_file():
                        col.image(str(fp), caption=cap, use_column_width=True)
            else:
                st.info('该实验目录下未找到 curves/ 曲线图。')


if __name__ == '__main__':
    main()
