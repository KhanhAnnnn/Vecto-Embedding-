import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import tiktoken
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="3D Name Embedding Explorer", layout="wide")

DEFAULT_NAMES = [
    "Vũ Khánh An",
    "Vũ Khánh Linh",
    "Nguyễn Ngọc Duy",
    "Trịnh Tuấn Thành",
]

MODEL_OPTIONS = {
    "all-MiniLM-L6-v2 (384 chiều)": "sentence-transformers/all-MiniLM-L6-v2",
    "paraphrase-multilingual-MiniLM-L12-v2 (384 chiều)": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
}

PALETTE = [
    "#FF6B6B",
    "#4ECDC4",
    "#FFD93D",
    "#6C5CE7",
    "#00B894",
    "#E17055",
    "#0984E3",
    "#F368E0",
    "#FF9F43",
    "#A29BFE",
    "#74B9FF",
    "#55EFC4",
    "#FAB1A0",
    "#FD79A8",
    "#E1B12C",
    "#44BD32",
    "#8C7AE6",
    "#00A8FF",
    "#C56CF0",
    "#3B3B98",
]

TSNE_RANDOM_STATE = 42
TSNE_LEARNING_RATE = "auto"
TSNE_INIT = "random"
TSNE_METRIC = "euclidean"


@st.cache_data
def get_tokenizer():
    return tiktoken.encoding_for_model("gpt-4o")


def tokenize_name(name: str):
    tokenizer = get_tokenizer()
    return tokenizer.encode(name.strip(), disallowed_special=())


@st.cache_resource
def get_embedding_model(model_name: str):
    return SentenceTransformer(model_name)


def build_token_feature_matrix(names, model_name):
    """Tạo ma trận embedding 384 chiều chuẩn hóa L2 và danh sách token minh họa."""
    if not names:
        return np.empty((0, 0), dtype=float), [], []

    all_tokens = []
    token_lists = []
    for name in names:
        tokens = tokenize_name(name)
        token_lists.append(tokens)
        all_tokens.extend(tokens)

    vocab = sorted(set(all_tokens))
    embeddings = get_embedding_model(model_name).encode(
        names,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(float)
    if embeddings.shape != (len(names), 384):
        raise RuntimeError(
            f"Embedding model phải trả về vector (n, 384), nhận được {embeddings.shape}."
        )
    return embeddings, vocab, token_lists


def reduce_dimensions(feature_matrix, algorithm: str, target_dim: int, perplexity: float = 2.0):
    """Giảm chiều dữ liệu từ embedding gốc 384 chiều xuống 2D hoặc 3D bằng PCA hoặc t-SNE."""
    rows, cols = feature_matrix.shape
    metadata = {
        "algorithm": algorithm,
        "target_dim": target_dim,
        "effective_dim": 0,
        "explained_variance_ratio": [],
        "total_explained_variance": 0.0,
        "warning": None,
        "tsne_params": None,
    }

    if rows == 0:
        return np.zeros((0, target_dim), dtype=float), metadata

    if rows == 1:
        metadata["warning"] = f"Chỉ có 1 mẫu nên không thể giảm chiều {algorithm} {target_dim}D."
        return np.zeros((1, target_dim), dtype=float), metadata

    if algorithm == "PCA":
        effective_dim = min(target_dim, rows, cols)
        if effective_dim < target_dim:
            metadata["warning"] = (
                f"Số mẫu ({rows}) nhỏ hơn số chiều mục tiêu ({target_dim}D). "
                f"PCA chỉ tính được {effective_dim} thành phần chính, trục còn lại được đặt bằng 0."
            )
        pca = PCA(n_components=effective_dim)
        # Giữ nguyên tọa độ PCA (chỉ dịch tâm theo PCA, không chia std từng trục)
        # để không làm sai lệch tỷ lệ phương sai và khoảng cách Euclid giữa các điểm.
        reduced = pca.fit_transform(feature_matrix)
        padded = np.zeros((rows, target_dim), dtype=float)
        padded[:, :effective_dim] = reduced

        ratios = [float(r) for r in pca.explained_variance_ratio_]
        while len(ratios) < target_dim:
            ratios.append(0.0)

        metadata["effective_dim"] = effective_dim
        metadata["explained_variance_ratio"] = ratios
        metadata["total_explained_variance"] = float(np.sum(pca.explained_variance_ratio_))
        return padded, metadata

    if algorithm == "t-SNE":
        if not (0 < perplexity < rows):
            raise ValueError(
                f"Giá trị perplexity ({perplexity}) phải lớn hơn 0 và nhỏ hơn số lượng mẫu ({rows})."
            )
        if rows < 5:
            metadata["warning"] = (
                f"Tập dữ liệu nhỏ ({rows} mẫu): t-SNE nhạy cảm với perplexity và khởi tạo ngẫu nhiên. "
                "Không diễn giải các trục t-SNE như thành phần chính PCA và không xem khoảng cách trên biểu đồ "
                "là thứ tự tương đồng chính xác của vector gốc."
            )
        tsne = TSNE(
            n_components=target_dim,
            perplexity=float(perplexity),
            random_state=TSNE_RANDOM_STATE,
            learning_rate=TSNE_LEARNING_RATE,
            init=TSNE_INIT,
            metric=TSNE_METRIC,
        )
        reduced = tsne.fit_transform(feature_matrix)
        metadata["effective_dim"] = target_dim
        metadata["tsne_params"] = {
            "n_components": target_dim,
            "perplexity": float(perplexity),
            "random_state": TSNE_RANDOM_STATE,
            "learning_rate": TSNE_LEARNING_RATE,
            "init": TSNE_INIT,
            "metric": TSNE_METRIC,
        }
        return reduced, metadata

    raise ValueError(f"Thuật toán không được hỗ trợ: {algorithm}")


def prepare_names_input():
    st.subheader("1) Nhập dữ liệu")
    uploaded_file = st.file_uploader(
        "Tải file từ vựng (.txt), mỗi từ trên một dòng:",
        type=["txt"],
    )
    raw_names = st.text_area(
        "Hoặc nhập thủ công, mỗi từ trên một dòng:",
        value="\n".join(DEFAULT_NAMES),
        height=160,
    )

    if uploaded_file is not None:
        file_text = uploaded_file.getvalue().decode("utf-8-sig")
        names = [line.strip() for line in file_text.splitlines() if line.strip()]
        st.caption(f"Đang dùng {len(names)} tên từ file: {uploaded_file.name}")
    else:
        names = [line.strip() for line in raw_names.splitlines() if line.strip()]

    names = list(dict.fromkeys(names))
    if not names:
        st.warning("Bạn chưa nhập tên nào. Hãy nhập ít nhất một tên hoặc tải file .txt.")
        st.stop()
    return names


def render_token_summary(names, token_lists):
    st.subheader("2) Token hóa minh họa (Tokenizer OpenAI gpt-4o)")
    st.caption(
        "Lưu ý: Tokenizer `gpt-4o` (`o200k_base`) chỉ dùng để minh họa cách tách token văn bản, "
        "không phải tokenizer thực tế mà `SentenceTransformer` sử dụng để tạo vector embedding."
    )
    for name, tokens in zip(names, token_lists):
        with st.expander(f"{name} ({len(tokens)} token)", expanded=False):
            st.code(tokens)


def _get_axis_labels(metadata, target_dim: int):
    if metadata["algorithm"] == "PCA":
        ratios = metadata["explained_variance_ratio"]
        return [f"PC{i + 1} ({ratios[i] * 100:.2f}%)" for i in range(target_dim)]
    return [f"t-SNE {i + 1}" for i in range(target_dim)]


def _compute_axis_ranges(coords, min_pad: float = 0.05):
    coord_min = coords.min(axis=0)
    coord_max = coords.max(axis=0)
    span = coord_max - coord_min
    padding = np.maximum(span * 0.25, min_pad)
    return [
        [float(coord_min[axis] - padding[axis]), float(coord_max[axis] + padding[axis])]
        for axis in range(coords.shape[1])
    ]


def _get_point_style(idx: int, root_idx: int):
    is_root = idx == root_idx
    color = "#F5F7FA" if is_root else PALETTE[idx % len(PALETTE)]
    return is_root, color


def render_2d_figure(names, coords_2d, root_name, top_neighbors, model_label, metadata):
    root_idx = names.index(root_name)
    axis_labels = _get_axis_labels(metadata, 2)
    axis_ranges = _compute_axis_ranges(coords_2d, min_pad=0.08)
    label_positions = ["top center", "bottom center", "top right", "bottom left"]

    fig = go.Figure()

    if top_neighbors:
        for _, _, neighbor_idx in top_neighbors:
            root_pt = coords_2d[root_idx]
            neighbor_pt = coords_2d[neighbor_idx]
            fig.add_trace(
                go.Scatter(
                    x=[root_pt[0], neighbor_pt[0]],
                    y=[root_pt[1], neighbor_pt[1]],
                    mode="lines",
                    line=dict(color="rgba(255,255,255,0.65)", width=2, dash="dot"),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

    for idx, name in enumerate(names):
        x, y = float(coords_2d[idx, 0]), float(coords_2d[idx, 1])
        is_root, color = _get_point_style(idx, root_idx)
        fig.add_trace(
            go.Scatter(
                x=[x],
                y=[y],
                mode="markers+text",
                marker=dict(
                    size=18 if is_root else 13,
                    color=color,
                    opacity=1,
                    line=dict(color="#FFD93D" if is_root else "rgba(255,255,255,0.85)", width=2 if is_root else 1),
                ),
                text=[f"★ {name}" if is_root else name],
                textfont=dict(size=14 if is_root else 13, color="white"),
                hovertemplate=(
                    f"<b>{name}</b><br>{axis_labels[0]}: %{{x:.4f}}<br>"
                    f"{axis_labels[1]}: %{{y:.4f}}<extra></extra>"
                ),
                textposition=label_positions[idx % len(label_positions)],
                showlegend=False,
            )
        )

    short_model = model_label.split(" (")[0]
    fig.update_layout(
        title=f"{short_model} | {metadata['algorithm']} 2D — Tên gốc: {root_name}",
        paper_bgcolor="#020914",
        plot_bgcolor="#020914",
        font=dict(color="white"),
        margin=dict(l=50, r=30, b=50, t=55),
        height=560,
        showlegend=False,
        xaxis=dict(
            title=dict(text=axis_labels[0], font=dict(size=15, color="white")),
            range=axis_ranges[0],
            tickfont=dict(size=12, color="white"),
            gridcolor="rgba(255,255,255,0.16)",
            zerolinecolor="rgba(255,255,255,0.28)",
            linecolor="rgba(255,255,255,0.4)",
        ),
        yaxis=dict(
            title=dict(text=axis_labels[1], font=dict(size=15, color="white")),
            range=axis_ranges[1],
            tickfont=dict(size=12, color="white"),
            gridcolor="rgba(255,255,255,0.16)",
            zerolinecolor="rgba(255,255,255,0.28)",
            linecolor="rgba(255,255,255,0.4)",
            scaleanchor="x",
            scaleratio=1,
        ),
    )
    return fig


def render_3d_figure(names, coords_3d, root_name, top_neighbors, model_label, metadata):
    root_idx = names.index(root_name)
    axis_labels = _get_axis_labels(metadata, 3)
    axis_ranges = _compute_axis_ranges(coords_3d, min_pad=0.08)
    label_positions = ["top center", "bottom center", "middle left", "middle right"]

    fig = go.Figure()

    if top_neighbors:
        for _, _, neighbor_idx in top_neighbors:
            root_pt = coords_3d[root_idx]
            neighbor_pt = coords_3d[neighbor_idx]
            fig.add_trace(
                go.Scatter3d(
                    x=[root_pt[0], neighbor_pt[0]],
                    y=[root_pt[1], neighbor_pt[1]],
                    z=[root_pt[2], neighbor_pt[2]],
                    mode="lines",
                    line=dict(color="rgba(255,255,255,0.65)", width=3),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

    for idx, name in enumerate(names):
        x, y, z = float(coords_3d[idx, 0]), float(coords_3d[idx, 1]), float(coords_3d[idx, 2])
        is_root, color = _get_point_style(idx, root_idx)
        fig.add_trace(
            go.Scatter3d(
                x=[x],
                y=[y],
                z=[z],
                mode="markers+text",
                marker=dict(
                    size=14 if is_root else 10,
                    color=color,
                    opacity=1,
                    line=dict(color="#FFD93D" if is_root else "rgba(255,255,255,0.85)", width=2 if is_root else 1),
                ),
                text=[f"★ {name}" if is_root else name],
                textfont=dict(size=14 if is_root else 13, color="white"),
                hovertemplate=(
                    f"<b>{name}</b><br>{axis_labels[0]}: %{{x:.4f}}<br>"
                    f"{axis_labels[1]}: %{{y:.4f}}<br>{axis_labels[2]}: %{{z:.4f}}<extra></extra>"
                ),
                textposition=label_positions[idx % len(label_positions)],
                showlegend=False,
            )
        )

    short_model = model_label.split(" (")[0]
    fig.update_layout(
        title=f"{short_model} | {metadata['algorithm']} 3D — Tên gốc: {root_name}",
        paper_bgcolor="#020914",
        plot_bgcolor="#020914",
        font=dict(color="white"),
        margin=dict(l=0, r=0, b=0, t=55),
        height=620,
        showlegend=False,
        scene=dict(
            bgcolor="#020914",
            xaxis=dict(
                title=dict(text=axis_labels[0], font=dict(size=14, color="white")),
                range=axis_ranges[0],
                tickfont=dict(size=11, color="white"),
                showbackground=True,
                backgroundcolor="#020914",
                gridcolor="rgba(255,255,255,0.18)",
                zerolinecolor="rgba(255,255,255,0.25)",
                linecolor="rgba(255,255,255,0.4)",
            ),
            yaxis=dict(
                title=dict(text=axis_labels[1], font=dict(size=14, color="white")),
                range=axis_ranges[1],
                tickfont=dict(size=11, color="white"),
                showbackground=True,
                backgroundcolor="#020914",
                gridcolor="rgba(255,255,255,0.18)",
                zerolinecolor="rgba(255,255,255,0.25)",
                linecolor="rgba(255,255,255,0.4)",
            ),
            zaxis=dict(
                title=dict(text=axis_labels[2], font=dict(size=14, color="white")),
                range=axis_ranges[2],
                tickfont=dict(size=11, color="white"),
                showbackground=True,
                backgroundcolor="#020914",
                gridcolor="rgba(255,255,255,0.18)",
                zerolinecolor="rgba(255,255,255,0.25)",
                linecolor="rgba(255,255,255,0.4)",
            ),
            camera=dict(
                eye=dict(x=1.65, y=1.35, z=1.1),
                center=dict(x=0, y=0, z=0),
                up=dict(x=0, y=0, z=1),
            ),
            aspectmode="data",
        ),
    )
    return fig


def render_projection_metadata(metadata, target_dim: int):
    if metadata["warning"]:
        st.warning(metadata["warning"])

    if metadata["algorithm"] == "PCA":
        ratios = metadata["explained_variance_ratio"]
        parts = [f"PC{i + 1}: {ratios[i] * 100:.2f}%" for i in range(target_dim)]
        total_pct = metadata["total_explained_variance"] * 100
        st.info(
            f"**PCA {target_dim}D — Tỷ lệ phương sai giải thích:** "
            + " | ".join(parts)
            + f" | **Tổng phương sai bảo toàn:** {total_pct:.2f}%"
        )
    elif metadata["tsne_params"]:
        p = metadata["tsne_params"]
        st.info(
            f"**t-SNE {target_dim}D — Tham số:** perplexity={p['perplexity']}, "
            f"random_state={p['random_state']}, learning_rate='{p['learning_rate']}', "
            f"init='{p['init']}', metric='{p['metric']}'"
        )


def render_projections(names, feature_matrix, root_name, top_neighbors, model_label, algorithm, space_choice, perplexity):
    st.subheader(f"3) Trực quan hóa không gian vector ({algorithm} — {space_choice})")
    st.caption(
        "Các đường nối từ tên gốc (★) đến các tên gần nhất được xác định theo Cosine Similarity trên vector gốc 384 chiều."
    )

    dims_to_render = [2, 3] if space_choice == "Cả 2D và 3D" else ([2] if space_choice == "2D" else [3])

    if len(dims_to_render) == 2:
        col_2d, col_3d = st.columns(2)
        with col_2d:
            coords_2d, meta_2d = reduce_dimensions(feature_matrix, algorithm, 2, perplexity=perplexity)
            render_projection_metadata(meta_2d, 2)
            fig_2d = render_2d_figure(names, coords_2d, root_name, top_neighbors, model_label, meta_2d)
            st.plotly_chart(fig_2d, use_container_width=True, config={"scrollZoom": True, "displayModeBar": True})
        with col_3d:
            coords_3d, meta_3d = reduce_dimensions(feature_matrix, algorithm, 3, perplexity=perplexity)
            render_projection_metadata(meta_3d, 3)
            fig_3d = render_3d_figure(names, coords_3d, root_name, top_neighbors, model_label, meta_3d)
            st.plotly_chart(fig_3d, use_container_width=True, config={"scrollZoom": True, "displayModeBar": True})
    else:
        dim = dims_to_render[0]
        coords, meta = reduce_dimensions(feature_matrix, algorithm, dim, perplexity=perplexity)
        render_projection_metadata(meta, dim)
        if dim == 2:
            fig = render_2d_figure(names, coords, root_name, top_neighbors, model_label, meta)
        else:
            fig = render_3d_figure(names, coords, root_name, top_neighbors, model_label, meta)
        st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": True, "displayModeBar": True})


def render_similarity(names, feature_matrix):
    st.subheader("4) So sánh Cosine similarity (trên vector gốc 384 chiều)")

    root_name = names[0]
    similarity_matrix = cosine_similarity(feature_matrix)
    similarity_df = pd.DataFrame(similarity_matrix, index=names, columns=names)

    root_scores = similarity_df.loc[root_name].drop(labels=root_name).sort_values(ascending=False)
    root_rank_df = pd.DataFrame({
        "Tên": root_scores.index,
        "Cosine_similarity_vs_root": root_scores.values,
    }).reset_index(drop=True)
    root_rank_df["Rank"] = np.arange(1, len(root_rank_df) + 1)
    root_rank_df = root_rank_df[["Rank", "Tên", "Cosine_similarity_vs_root"]]

    if not root_rank_df.empty:
        st.markdown(f"**Tên gốc:** {root_name}")
        st.markdown(
            f"**Tên gần gốc nhất:** **{root_rank_df.iloc[0]['Tên']}** với hệ số **{root_rank_df.iloc[0]['Cosine_similarity_vs_root']:.4f}**"
        )
        if len(root_rank_df) > 1:
            st.markdown(
                f"**Tên gần thứ 2:** **{root_rank_df.iloc[1]['Tên']}** với hệ số **{root_rank_df.iloc[1]['Cosine_similarity_vs_root']:.4f}**"
            )
        if len(root_rank_df) > 2:
            st.markdown(
                f"**Tên gần thứ 3:** **{root_rank_df.iloc[2]['Tên']}** với hệ số **{root_rank_df.iloc[2]['Cosine_similarity_vs_root']:.4f}**"
            )

    st.dataframe(root_rank_df.round({"Cosine_similarity_vs_root": 4}), use_container_width=True)

    st.markdown("### Bảng cosine similarity toàn bộ")
    st.dataframe(similarity_df.round(4), use_container_width=True)

    return root_name, root_rank_df, similarity_matrix


def main():
    st.title("3D Name Embedding Explorer")
    st.caption(
        "Chuyển đổi tên thành vector embedding 384 chiều, tính Cosine Similarity trên không gian gốc, "
        "và trực quan hóa bằng PCA / t-SNE (2D & 3D)."
    )

    col_model, col_algo, col_space = st.columns([2, 1, 1.3])
    with col_model:
        selected_model_label = st.radio(
            "Chọn model embedding:",
            options=list(MODEL_OPTIONS),
            horizontal=False,
        )
    with col_algo:
        selected_algorithm = st.radio(
            "Thuật toán giảm chiều:",
            options=["PCA", "t-SNE"],
            horizontal=False,
        )
    with col_space:
        selected_space = st.radio(
            "Không gian trực quan hóa:",
            options=["2D", "3D", "Cả 2D và 3D"],
            horizontal=False,
        )

    selected_model_name = MODEL_OPTIONS[selected_model_label]
    names = prepare_names_input()

    perplexity = 2.0
    if selected_algorithm == "t-SNE":
        n_samples = len(names)
        if n_samples < 2:
            st.warning("Cần ít nhất 2 tên khác nhau để chạy t-SNE.")
        else:
            max_perp = max(1.0, float(n_samples) - 0.5)
            default_perp = min(2.0, max_perp)
            perplexity = st.slider(
                "Cấu hình Perplexity cho t-SNE (0 < perplexity < số lượng mẫu):",
                min_value=0.5 if n_samples == 2 else 1.0,
                max_value=max_perp,
                value=default_perp,
                step=0.5,
            )

    feature_matrix, vocab, token_lists = build_token_feature_matrix(names, selected_model_name)

    root_name, root_rank_df, similarity_matrix = render_similarity(names, feature_matrix)
    top_neighbors = []
    if len(names) > 1:
        root_idx = 0
        ordered_indices = np.argsort(similarity_matrix[root_idx])[::-1]
        ordered_indices = [idx for idx in ordered_indices if idx != root_idx][:3]
        for idx in ordered_indices:
            neighbor_name = names[idx]
            score = float(similarity_matrix[root_idx, idx])
            top_neighbors.append((neighbor_name, score, idx))

    render_token_summary(names, token_lists)
    render_projections(
        names=names,
        feature_matrix=feature_matrix,
        root_name=root_name,
        top_neighbors=top_neighbors,
        model_label=selected_model_label,
        algorithm=selected_algorithm,
        space_choice=selected_space,
        perplexity=perplexity,
    )

    with st.expander("Thông tin kỹ thuật"):
        st.write(f"Số tên đang hiển thị: {len(names)}")
        st.write(f"Kích thước vocab minh họa: {len(vocab)}")
        st.write("Tokenizer minh họa: gpt-4o / o200k_base (chỉ để minh họa, không dùng để tạo embedding).")
        st.write(
            f"Embedding đang dùng: {selected_model_name}, vector chuẩn hóa L2 384 chiều → "
            f"Cosine Similarity trên vector gốc → Giảm chiều {selected_algorithm} ({selected_space})."
        )


if __name__ == "__main__":
    main()
