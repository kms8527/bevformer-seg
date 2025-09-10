import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from functools import partial
import torch
import os
import math
from mpl_toolkits.mplot3d import Axes3D
def visualize_bev_heatmap(bev_embed, bev_h, bev_w, img_metas, layer_id=None):
    if layer_id is not None:
        bev_embed = bev_embed.permute(1, 0, 2) # (B, H*W, C) -> (H*W, B, C)
        
    if bev_embed.dim() == 3:  # (H*W, B, C)
        bev = bev_embed.permute(1, 2, 0).contiguous()       # (B, C, H*W)
        bev = bev.view(bev.shape[0], bev.shape[1], bev_h, bev_w)  # (B, C, H, W)
    elif bev_embed.dim() == 4:  # (B, C, H, W)
        bev = bev_embed
    else:
        raise ValueError("Unexpected shape")

    # 채널 L2-노름 (강조 추천)
    bev_l2 = torch.norm(bev, dim=1)   # (B, H, W)

    # (선택) 채널 평균
    bev_mean = bev.mean(dim=1)        # (B, H, W)

    # 시각화를 위해 [0,1] 정규화
    def minmax(x):
        x = x - x.min()
        return x / (x.max() + 1e-6)

    bev_l2 = minmax(bev_l2)
    
    m = bev_l2[0].detach().cpu().numpy()

    sample_idx = img_metas[0]['sample_idx']
    seg_result_path = os.path.join('/home/a/vision/BEVFormer_segmentation_detection/visual_seg_det', sample_idx) + '.jpg'
    seg_result_visual_flag = os.path.exists(seg_result_path)
    fig, axes = plt.subplots(2, 1, figsize=(8, 10))  # 2행 1열

    # 첫 번째 (BEV 히트맵)
    axes[0].imshow(m, origin='lower', cmap='viridis')
    if layer_id is not None:
        axes[0].set_title(f"BEV feature heatmap (layer {layer_id}) - sample {sample_idx}")
    else:
        axes[0].set_title(f"result: {seg_result_visual_flag} token: {sample_idx}")
    axes[0].axis("off")

    # 두 번째 (Segmentation 결과)
    if seg_result_visual_flag:
        img = plt.imread(seg_result_path)
        img = img[::-1, :, :]
        axes[1].imshow(img, origin='lower')
        axes[1].set_title(f"Segmentation result: {sample_idx}")
        axes[1].axis("off")
    else:
        axes[1].imshow(m, origin='lower')
        axes[1].set_title("No segmentation result available")
        axes[1].axis("off")

    plt.tight_layout()
    plt.show()
    # plt.imsave('./bev_heatmap/' + str(sample_idx) + '.jpg', bev_l2[0].detach().cpu().numpy(), cmap='viridis')
    # plt.savefig('./sync_heatmap/' + str(sample_idx) + '.jpg', bbox_inches='tight', pad_inches=0.1)
    
    print(f"BEV feature shape: {bev.shape}, BEV feature L2-norm shape: {bev_l2.shape}")



@torch.no_grad()
def _pick_qd_from_click(viz, b_flat, click_xy_px, img_wh):
    """클릭(픽셀) 기준 가장 가까운 (q_sel, d_sel) 반환."""
    """_summary_

    Returns:
        q_sel: int - 이미지에서 선택된 reference points의 Q 인덱스 (query index)
        d_sel: int - 이미지에서 선택된 reference points의 D 인덱스 (dimension index)
        
    """
    pts0 = viz["sampling_points"]  # [B,Q,1,1,1,D,2] (정규화 uv)
    _, Q, _, _, _, D, _ = pts0.shape
    W_img, H_img = img_wh
    u = click_xy_px[0] / float(W_img)
    v = click_xy_px[1] / float(H_img)
    click_uv = np.array([u, v], dtype=np.float32)

    base = pts0[b_flat, :, 0, 0, 0].numpy()   # [Q, D, 2]
    diff = base - click_uv[None, None, :]     # [Q, D, 2]
    dists = np.linalg.norm(diff, axis=-1)     # [Q, D]
    q_sel, d_sel = np.unravel_index(np.argmin(dists), dists.shape)
    return q_sel, d_sel, click_uv

def _weights_slice_P(atts, b, q, h, l, P, D, d_sel):
    """attention_weights가 [..,P] 또는 [..,P*D]인 경우 모두에서 길이 P의 가중치 벡터를 꺼냄."""
    w_slice = atts[b, q, h, l]
    if w_slice.shape[-1] == P:
        return w_slice           # [P]
    else:
        return w_slice.view(P, D)[:, d_sel]  # [P]

@torch.no_grad()
def viz_offsets_aggregate_on_image(
    viz, img_paths, 
    topk_per_tile=4, draw_arrows=True, draw_ref_points=True,
):
    """ 
    클릭한 한 장의 이미지 위에:
    - 클릭 위치(★), 기준 ref(X)
    - 모든 head×level에서의 샘플 위치(원, 크기=가중치), 오프셋 화살표
    를 '레벨별 색상'으로 집계해서 시각화.

    Args:
      viz: {'sampling_locations':[B*n_cams, Q,H,L,P,D,2],
            'sampling_points':[B*n_cams, Q,1,1,1,D,2],
            'attention_weights':[B*n_cams, Q,H,L,P] or [B*n_cams, Q,H,L,P*D],
            'spatial_shapes':[L,2]}
      img_path: 클릭한 카메라 프레임 경로 (JPG OK)
      click_xy_px: (x,y) 픽셀 좌표
      topk_per_tile: (h,l)마다 상위 P중 top-k만 뽑아 표시 (너무 많을 때 가독성 ↑)
      draw_arrows: 오프셋 화살표 그릴지 여부
    """
    locs   = viz["sampling_locations"]   # [B*n_cams, Q,H,L,P,D,2]
    pts0   = viz["sampling_points"]      # [B*n_cams, Q,1,1,1,D,2]
    atts   = viz["attention_weights"]    # [B*n_cams, Q,H,L,P] or [B*n_cams, Q,H,L,P*D]
    shapes = viz["spatial_shapes"]       # [L,2]

    B, Q, H, L, P, D, _ = locs.shape
    assert B >= 1
    # click_xy_px, b_flat
    img, b_flat, click_xy_px = select_img(img_paths, pts0, draw_ref_points)
    # imgs = [mpimg.imread(p) for p in img_paths]
    H_img, W_img = img.shape[:2]
    
    # 1) 클릭 → (q_sel, d_sel)
    q_sel, d_sel, click_uv = _pick_qd_from_click(viz, b_flat, click_xy_px, (W_img, H_img)) # ref pts의 img상 2D index 추출
    click_px = np.array([click_xy_px[0], click_xy_px[1]], dtype=np.float32)

    # 2) 기준 ref (정규화 → 픽셀)
    base_uv = pts0[b_flat, q_sel, 0, 0, 0, d_sel, :].numpy()    # reference point 추출 (아직 정규화 상태)
    base_px = np.array([base_uv[0] * W_img, base_uv[1] * H_img], dtype=np.float32) # reference point 추출

    # 3) 레벨별로 색상을 줘서, 모든 head×level 샘플을 한 그림에 집계
    level_colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red',
                    'tab:purple', 'tab:brown', 'tab:pink', 'tab:gray']  # L<=8 가정
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(img)
    ax.scatter([click_px[0]], [click_px[1]], marker='*', s=120, c='gold', edgecolor='k', linewidths=0.6, label='click')
    valid_ref = (0 <= base_uv[0] <= 1) and (0 <= base_uv[1] <= 1)
    ax.scatter([base_px[0]], [base_px[1]], marker='x', s=80,
               c=('tab:cyan' if valid_ref else 'red'),
               linewidths=1.6, label='ref (base)')

    # 4) 모든 head×level 순회, 각 타일에서 top-k 샘플 집계 표시
    total_pts = 0
    for l in range(L):
        color = level_colors[l % len(level_colors)]
        sampled_u, sampled_v, sampled_s = [], [], []
        arrows = []  # (u0,v0, du,dv)
        for h in range(H):
            loc_pd = locs[b_flat, q_sel, h, l, :, d_sel, :]      # [P,2] (정규화)
            w_p   = _weights_slice_P(atts, b_flat, q_sel, h, l, P, D, d_sel)  # [P]
            # top-k
            if topk_per_tile is not None and 0 < topk_per_tile < P:
                idx = torch.topk(w_p, k=topk_per_tile).indices
                loc_pd = loc_pd[idx]
                w_p    = w_p[idx]
            # → 픽셀로 변환
            u = (loc_pd[:, 0].numpy() * W_img)
            v = (loc_pd[:, 1].numpy() * H_img)
            s = (w_p.numpy() / (w_p.max().item() + 1e-9)) * 140 + 24
            sampled_u.append(u); sampled_v.append(v); sampled_s.append(s)
            if draw_arrows:
                du = u - base_px[0]; dv = v - base_px[1]
                arrows.append((u, v, du, dv))
            total_pts += loc_pd.shape[0]

        # 레벨별로 한 번에 그리기
        if sampled_u:
            U = np.concatenate(sampled_u); V = np.concatenate(sampled_v); S = np.concatenate(sampled_s)
            ax.scatter(U, V, s=S, alpha=0.85, c=color, label=f'sampled (L{l})')
            if draw_arrows and arrows:
                Uall = np.concatenate([a[0] for a in arrows])
                Vall = np.concatenate([a[1] for a in arrows])
                DU   = np.concatenate([a[2] for a in arrows])
                DV   = np.concatenate([a[3] for a in arrows])
                ax.quiver(np.full_like(Uall, base_px[0]), np.full_like(Vall, base_px[1]),
                          DU, DV, angles='xy', scale_units='xy', scale=1.0,
                          width=0.0022, alpha=0.35, color=color)

    ax.set_title(f"cam={b_flat}, click=({int(click_px[0])},{int(click_px[1])})  "
                 f"q={q_sel}, d={d_sel}  |  points drawn={total_pts}")
    ax.invert_yaxis()
    ax.legend(loc='best', fontsize=8)
    ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout()
    plt.show()

def select_img(img_paths, ref_points, draw_ref_points=False, max_cols=3, window_title="Select camera & click"):
    """
    img_paths: list[str]  (예: kwargs['img_metas'][0]['filename'])
    return:
      img: np.ndarray [H,W,(C)]  - 클릭한 이미지 배열
      b_flat: int                - 클릭한 이미지 인덱스 (batch=1 → 곧바로 b_flat)
      click_xy_px: (x, y) float  - 클릭 픽셀 좌표
    """
    assert isinstance(img_paths, (list, tuple)) and len(img_paths) > 0, "img_paths must be a non-empty list"
    n = len(img_paths)

    # --- headless(창 못 띄우는) 환경이면: 0번 이미지 중앙을 기본값으로 반환 ---
    backend = matplotlib.get_backend().lower()
    non_interactive = ('agg', 'pdf', 'ps', 'svg', 'template')
    headless = (backend in non_interactive) or (os.environ.get('DISPLAY') is None)

    if headless:
        img = mpimg.imread(img_paths[0])
        H, W = img.shape[:2]
        b_flat = 0
        click_xy_px = (W * 0.5, H * 0.5)
        print("[select_img] Headless backend detected -> "
              f"auto-select cam={b_flat}, click={click_xy_px}")
        return img, b_flat, click_xy_px

    # --- 인터랙티브 모드: 그리드로 띄우고 클릭 받기 ---
    imgs = [mpimg.imread(p) for p in img_paths]

    cols = min(max_cols, n)
    rows = math.ceil(n / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.5 * rows))
    if hasattr(fig.canvas.manager, "set_window_title"):
        fig.canvas.manager.set_window_title(window_title)

    # axes를 1차원 배열로
    if isinstance(axes, np.ndarray):
        axes = axes.ravel()
    else:
        axes = [axes]

    ax_to_idx = {}
    for i in range(len(axes)):
        ax = axes[i]
        if i < n:
            ax.imshow(imgs[i])
            ax.set_title(f"cam {i}")
            ax.axis('off')
            ax_to_idx[ax] = i
        else:
            ax.axis('off')
    
        if draw_ref_points:
            H, W = imgs[i].shape[:2]
            xy = ref_points[..., :2]                        # (..., 2) normalized in [0,1]
            mask = (xy[...,0] >= 0) & (xy[...,0] <= 1) & (xy[...,1] >= 0) & (xy[...,1] <= 1)

            x = (xy[...,0] * (W - 1))[mask].detach().cpu().numpy().reshape(-1)
            y = (xy[...,1] * (H - 1))[mask].detach().cpu().numpy().reshape(-1)

            ax.scatter(x, y, marker='.', s=20, alpha=0.1, label='ref pts')
            # ax.scatter(ref_points[:,:,0].view() * imgs[i].shape[1], 
            #            ref_points[:,:,1] * imgs[i].shape[0],
            #            marker='o', s=20, c='red', alpha=0.5, label='ref pts')
        

    plt.tight_layout()

    # 클릭 결과 저장용
    result = {"picked": False, "idx": None, "xy": None}

    def on_click(event):
        if event.inaxes not in ax_to_idx:
            return
        if event.xdata is None or event.ydata is None:
            return
        idx = ax_to_idx[event.inaxes]
        x, y = float(event.xdata), float(event.ydata)
        result["picked"] = True
        result["idx"] = idx
        result["xy"] = (x, y)
        # 클릭 즉시 창 닫기
        plt.close(event.canvas.figure)

    cid = fig.canvas.mpl_connect('button_press_event', on_click)
    plt.show(block=sTrue)
    fig.canvas.mpl_disconnect(cid)

    # 사용자가 창을 그냥 닫은 경우 대비: 기본값 반환(0번 중앙)
    if not result["picked"]:
        img = imgs[0]
        H, W = img.shape[:2]
        b_flat = 0
        click_xy_px = (W * 0.5, H * 0.5)
        print("[select_img] No click -> default cam=0 center returned")
        return img, b_flat, click_xy_px

    # 정상 클릭
    b_flat = result["idx"]
    img = imgs[b_flat]
    click_xy_px = result["xy"]
    return img, b_flat, click_xy_px


# def viz_offsets_aggregate_on_bev(viz, img_paths, 
#      draw_ref_points=True)



# ===== 유틸 =====
def _to_np(x):
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else x

# ===== (A) 리배치 pos 재구성: bev_mask로 만든 인덱스와 '같은 방식' 사용 =====
@torch.no_grad()
def make_pos_map_from_bev_mask(bev_mask, b=0):
    """
    bev_mask: [n_cams, B, HW, D]
    return:
      pos_map:   [n_cams, HW]  (q_lin -> pos, 없으면 -1)
      valid_len: [n_cams]      (카메라별 Q 길이)
      idx_list:  list[n_cams] of Tensor[N_cam] (리배치에 사용된 원래 q_lin들)
    """
    n_cams, B, HW, D = bev_mask.shape
    device = bev_mask.device

    # ★ 네 리배치 코드와 '동일한 방식'으로 인덱스 생성: sum(-1).nonzero().squeeze(-1)
    pos_map = -torch.ones(n_cams, HW, dtype=torch.long, device=device)
    valid_len = torch.zeros(n_cams, dtype=torch.long, device=device)
    idx_list = []

    for cam in range(n_cams):
        # mask_per_img = bev_mask[cam]  # [B, HW, D]
        # index_query_per_img = mask_per_img[0].sum(-1).nonzero().squeeze(-1)
        lin_idx = bev_mask[cam, b].sum(-1).nonzero(as_tuple=False).squeeze(-1)  # [N_cam]
        idx_list.append(lin_idx)
        n = int(lin_idx.numel())
        valid_len[cam] = n
        if n > 0:
            pos_map[cam, lin_idx] = torch.arange(n, device=device, dtype=torch.long)
    return pos_map, valid_len, idx_list

# ===== (B) pos 보정: anchors 기준으로 viz와 rebatched 간 불일치시 자동 탐색 =====
@torch.no_grad()
def fix_pos_if_mismatch(b, cam, pos, reference_points_rebatch, viz, atol=5e-4, search_window=None):
    """
    rebatched anchors와 viz sampling_points가 불일치할 때,
    같은 카메라(Q 축)에서 anchors를 직접 매칭해서 옳은 pos를 찾아냄.
    """
    if pos < 0:
        return pos  # 어차피 없음

    B, n_cams, Q, D, _ = reference_points_rebatch.shape
    cam_b = b * n_cams + cam

    # 현재 pos의 두 소스 앵커
    anchors_reb = reference_points_rebatch[b, cam, pos]             # (D,2)
    anchors_viz = viz['sampling_points'][cam_b, pos, 0, 0, 0]       # (D,2)

    if torch.allclose(anchors_reb, anchors_viz, atol=atol):
        return pos  # 일치 OK

    # 불일치 → 주변/전범위 탐색 (기본: 전범위)
    if search_window is None:
        start, end = 0, Q
    else:
        start = max(0, pos - search_window)
        end   = min(Q, pos + search_window + 1)

    # 가장 잘 맞는 pos 찾기
    best_pos, best_err = pos, float('inf')
    for p in range(start, end):
        a_v = viz['sampling_points'][cam_b, p, 0, 0, 0]  # (D,2)
        err = torch.max(torch.abs(a_v - anchors_reb)).item()
        if err < best_err:
            best_err, best_pos = err, p

    # 충분히 가깝다면 교체
    if best_err <= atol:
        return best_pos
    return pos  # 그대로 둠(경고는 호출부에서)

# ===== (C) 카메라 이미지 오버레이 =====
def overlay_for_clicked_pixel(
    viz, bev_mask, reference_points_rebatch, imgs,
    H, W, u, v, b=0, level=0, head=None, topk=200, draw_arrows=True, figsize=(8,6),
    atol_anchor_match=5e-4
):
    """
    클릭한 BEV (u,v)에 대해 카메라별 anchors/locations/attn을 이미지에 표시.
    - 리배치 pos는 bev_mask로 재구성
    - anchors 불일치 시 자동 보정 시도
    """
    n_cams = bev_mask.shape[0]
    q_lin = int(v) * W + int(u)
    pos_map, valid_len, _ = make_pos_map_from_bev_mask(bev_mask, b=b)

    spatial_shapes = viz['spatial_shapes'].to(dtype=torch.long, device=bev_mask.device)  # [L,2]
    Hl, Wl = int(spatial_shapes[level, 0].item()), int(spatial_shapes[level, 1].item())

    results = []
    for cam in range(n_cams):
        pos = int(pos_map[cam, q_lin].item())
        if pos < 0 or pos >= int(valid_len[cam].item()):
            # 이 카메라에선 리배치되지 않음
            continue

        # (선택) pos-보정: anchors 기준으로 viz와 재확인
        pos_fixed = fix_pos_if_mismatch(b, cam, pos, reference_points_rebatch, viz, atol=atol_anchor_match)
        if pos_fixed != pos:
            pos = pos_fixed

        cam_b = b * n_cams + cam
        img = imgs[cam]
        H_img, W_img = img.shape[:2]
        sx, sy = W_img / float(Wl), H_img / float(Hl)

        # anchors
        anchors = viz['sampling_points'][cam_b, pos, 0, 0, 0]   # (D,2) normalized
        anchors_px = _to_np(anchors) * np.array([Wl, Hl], np.float32)
        anchors_img = anchors_px * np.array([sx, sy], np.float32)

        # locations & attention
        locs = viz['sampling_locations'][cam_b, pos]            # (Hh,L,P,D,2), normalized
        attn = viz['attention_weights'][cam_b, pos]             # (Hh,L,P) or (Hh,L,P*D)
        Hh, L, P, D, _ = locs.shape
        if attn.shape[-1] == P:
            attn = attn.unsqueeze(-1).expand(Hh, L, P, D)       # (Hh,L,P,D)
        else:
            attn = attn.view(Hh, L, P, D)

        locs_l = locs[:, level] * torch.tensor([Wl, Hl], device=locs.device)  # (Hh,P,D,2) feat px
        locs_img = _to_np(locs_l) * np.array([sx, sy], np.float32)            # (Hh,P,D,2)
        attn_l = _to_np(attn[:, level])                                       # (Hh,P,D)

        # head 선택/평균
        if head is not None:
            A = attn_l[head]                     # (P,D)
            L_ = locs_img[head]                  # (P,D,2)
        else:
            A = attn_l.mean(axis=0)              # (P,D)
            L_ = locs_img.mean(axis=0)           # (P,D,2)

        Pn, Dn = A.shape
        weights = A.reshape(-1)
        pts     = L_.reshape(-1, 2)

        # 유효/TopK
        valid = (
            (pts[:,0] >= 0) & (pts[:,0] <= W_img-1) &
            (pts[:,1] >= 0) & (pts[:,1] <= H_img-1) &
            np.isfinite(pts).all(axis=1)
        )
        pts = pts[valid]
        weights = weights[valid]
        if pts.shape[0] > topk:
            top_idx = np.argpartition(-weights, topk-1)[:topk]
            pts = pts[top_idx]; weights = weights[top_idx]

        # 시각화
        if weights.size > 0:
            w = weights - weights.min()
            if w.max() > 0: w = w / w.max()
        else:
            w = weights
        sizes = 10.0 + 90.0 * w

        plt.figure(figsize=figsize)
        plt.imshow(img)
        plt.scatter(anchors_img[:,0], anchors_img[:,1], marker='x', s=120, linewidths=2, label='anchors (D)')
        plt.scatter(pts[:,0], pts[:,1], s=sizes, alpha=0.7, label='samples (weighted)')

        # 간단 화살표: 최근접 anchor 연결
        if draw_arrows and pts.shape[0] > 0 and anchors_img.shape[0] > 0:
            diff = pts[:, None, :] - anchors_img[None, :, :]    # (Ns,D,2)
            d2 = np.sum(diff*diff, axis=-1)                     # (Ns,D)
            nn = np.argmin(d2, axis=1)
            for i in range(pts.shape[0]):
                ax, ay = anchors_img[nn[i]]
                lx, ly = pts[i]
                plt.plot([ax, lx], [ay, ly], linewidth=0.8, alpha=0.4)

        plt.title(f"cam {cam} | BEV(u={u}, v={v}) → L{level} | " + (f"head={head}" if head is not None else "head-avg"))
        plt.legend(loc='lower right')
        plt.show()

        results.append(dict(cam=cam, anchors_img=anchors_img, samples_img=pts, weights=weights))
    return results

# ===== (D) BEV 맵 띄우고 클릭 이벤트로 (u,v) 받아 실행 =====
def show_bev_and_pick_then_overlay(
    bev_map, bev_mask, reference_points_rebatch, viz, imgs,
    H, W, b=0, level=0, head=None, topk=200, draw_arrows=True, figscale=(6,6)
):
    fig, ax = plt.subplots(1, 1, figsize=figscale)
    im = ax.imshow(bev_map, origin='upper', extent=[0, W, 0, H], interpolation='nearest')
    ax.set_title("Click BEV (x=u, y=v). Window closes on click.")
    ax.set_xlabel("u (0..W-1)"); ax.set_ylabel("v (0..H-1)")
    plt.tight_layout()

    result = {"picked": False, "xy": None}
    ax_to_idx = {ax: 0}

    def on_click(event):
        if event.inaxes not in ax_to_idx or event.xdata is None or event.ydata is None:
            return
        x, y = float(event.xdata), float(event.ydata)
        u = int(np.clip(np.round(x), 0, W-1))
        v = int(np.clip(np.round(y), 0, H-1))
        result["picked"] = True
        result["xy"] = (u, v)
        plt.close(event.canvas.figure)

    fig.canvas.mpl_connect('button_press_event', on_click)
    plt.show()

    if not result["picked"]:
        print("No click.")
        return None

    u, v = result["xy"]
    print(f"Picked BEV pixel (u={u}, v={v})")
    return overlay_for_clicked_pixel(
        viz, bev_mask, reference_points_rebatch, imgs,
        H, W, u, v, b=b, level=level, head=head, topk=topk, draw_arrows=draw_arrows
    )